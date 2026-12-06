#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace minimalmatching
{
    inline size_t resolveNumThreads(int requestedThreads)
    {
        if (requestedThreads == 1)
        {
            return 1;
        }
        if (requestedThreads <= 0)
        {
            const unsigned int hw = std::thread::hardware_concurrency();
            return hw > 0 ? static_cast<size_t>(hw) : 1;
        }
        return static_cast<size_t>(requestedThreads);
    }

    namespace detail
    {
        inline thread_local bool g_inParallelForWorker = false;

        // Lightweight zero-dependency C++20 persistent thread pool with zero-allocation
        // deterministic parallel-for dispatches (avoids per-call pthread spawn overhead).
        class ParallelForPool
        {
        public:
            static constexpr size_t kMaxChunks = 256;

            static ParallelForPool& instance()
            {
                static ParallelForPool pool;
                return pool;
            }

            template <typename ChunkFunc>
            void dispatch(size_t numChunks, const ChunkFunc& runChunk)
            {
                if (numChunks <= 1)
                {
                    if (numChunks == 1)
                    {
                        runChunk(0);
                    }
                    return;
                }
                if (numChunks > kMaxChunks)
                {
                    numChunks = kMaxChunks;
                }

                // Prevent deadlocks on nested calls or concurrent external callers
                if (g_inParallelForWorker)
                {
                    for (size_t c = 0; c < numChunks; ++c)
                    {
                        runChunk(c);
                    }
                    return;
                }

                std::unique_lock<std::mutex> dispatchLock(dispatchMutex, std::try_to_lock);
                if (!dispatchLock.owns_lock())
                {
                    for (size_t c = 0; c < numChunks; ++c)
                    {
                        runChunk(c);
                    }
                    return;
                }

                const size_t workerChunks = numChunks - 1;
                {
                    std::lock_guard<std::mutex> lk(queueMutex);
                    ensureWorkersLocked(workerChunks);
                    activeChunks = numChunks;
                    currentThunk = [](const void* ctx, size_t chunkIdx) {
                        (*static_cast<const ChunkFunc*>(ctx))(chunkIdx);
                    };
                    currentCtx = &runChunk;
                    firstException = nullptr;
                    remainingWorkers.store(workerChunks, std::memory_order_release);
                    ++generation;
                }
                workCv.notify_all();

                // Execute chunk 0 on the calling thread
                try
                {
                    g_inParallelForWorker = true;
                    runChunk(0);
                    g_inParallelForWorker = false;
                }
                catch (...)
                {
                    g_inParallelForWorker = false;
                    captureException(std::current_exception());
                }

                // Wait for all active worker chunks [1, numChunks) to finish
                {
                    std::unique_lock<std::mutex> dlk(doneMutex);
                    doneCv.wait(dlk, [this]() {
                        return remainingWorkers.load(std::memory_order_acquire) == 0;
                    });
                }

                std::exception_ptr exc;
                {
                    std::lock_guard<std::mutex> lk(queueMutex);
                    currentThunk = nullptr;
                    currentCtx = nullptr;
                    activeChunks = 0;
                    exc = firstException;
                    firstException = nullptr;
                }
                if (exc)
                {
                    std::rethrow_exception(exc);
                }
            }

        private:
            ParallelForPool() = default;

            ~ParallelForPool()
            {
                {
                    std::lock_guard<std::mutex> lk(queueMutex);
                    stop = true;
                    ++generation;
                }
                workCv.notify_all();
                for (std::thread& t : workers)
                {
                    if (t.joinable())
                    {
                        t.join();
                    }
                }
            }

            ParallelForPool(const ParallelForPool&) = delete;
            ParallelForPool& operator=(const ParallelForPool&) = delete;

            void captureException(std::exception_ptr ep)
            {
                std::lock_guard<std::mutex> lk(excMutex);
                if (!firstException)
                {
                    firstException = ep;
                }
            }

            void ensureWorkersLocked(size_t neededWorkers)
            {
                while (workers.size() < neededWorkers)
                {
                    const size_t workerIdx = workers.size();
                    const uint64_t initialGen = generation;
                    workers.emplace_back([this, workerIdx, initialGen]() {
                        workerLoop(workerIdx, initialGen);
                    });
                }
            }

            void workerLoop(size_t workerIdx, uint64_t myGen)
            {
                const size_t myChunk = workerIdx + 1;
                while (true)
                {
                    void (*thunk)(const void*, size_t) = nullptr;
                    const void* ctx = nullptr;
                    bool hasWork = false;
                    {
                        std::unique_lock<std::mutex> lk(queueMutex);
                        workCv.wait(lk, [this, myGen]() {
                            return stop || generation != myGen;
                        });
                        if (stop)
                        {
                            return;
                        }
                        myGen = generation;
                        if (myChunk < activeChunks && currentThunk != nullptr)
                        {
                            hasWork = true;
                            thunk = currentThunk;
                            ctx = currentCtx;
                        }
                    }

                    if (hasWork)
                    {
                        try
                        {
                            g_inParallelForWorker = true;
                            thunk(ctx, myChunk);
                            g_inParallelForWorker = false;
                        }
                        catch (...)
                        {
                            g_inParallelForWorker = false;
                            captureException(std::current_exception());
                        }

                        if (remainingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1)
                        {
                            std::lock_guard<std::mutex> dlk(doneMutex);
                            doneCv.notify_one();
                        }
                    }
                }
            }

            std::mutex dispatchMutex;
            std::mutex queueMutex;
            std::condition_variable workCv;
            std::mutex doneMutex;
            std::condition_variable doneCv;
            std::mutex excMutex;

            std::vector<std::thread> workers;
            uint64_t generation = 0;
            bool stop = false;
            size_t activeChunks = 0;
            void (*currentThunk)(const void*, size_t) = nullptr;
            const void* currentCtx = nullptr;
            std::atomic<size_t> remainingWorkers{0};
            std::exception_ptr firstException = nullptr;
        };
    } // namespace detail

    // Computes the number of deterministic chunks for a parallel range loop.
    inline size_t computeParallelChunkCount(size_t begin,
                                            size_t end,
                                            int requestedThreads,
                                            size_t minItemsPerChunk = 1)
    {
        if (end <= begin) return 0;
        const size_t count = end - begin;
        const size_t maxThreads = std::min(resolveNumThreads(requestedThreads), detail::ParallelForPool::kMaxChunks);
        if (maxThreads <= 1 || count <= minItemsPerChunk)
        {
            return 1;
        }
        const size_t maxByGrain = std::max<size_t>(1, count / std::max<size_t>(1, minItemsPerChunk));
        return std::min({maxThreads, count, maxByGrain});
    }

    // Partitions [begin, end) into deterministic contiguous ranges [chunkBegin, chunkEnd)
    // (optionally aligned to `alignStep` to prevent cache-line false sharing) and invokes
    // `body(chunkId, chunkBegin, chunkEnd)` with unique chunkId in [0, numChunks).
    template <typename RangeFunc>
    inline size_t parallelForRange(size_t begin,
                                   size_t end,
                                   int requestedThreads,
                                   const RangeFunc& body,
                                   size_t minItemsPerChunk = 1,
                                   size_t alignStep = 1)
    {
        if (end <= begin) return 0;
        const size_t count = end - begin;
        const size_t nChunks = computeParallelChunkCount(begin, end, requestedThreads, minItemsPerChunk);
        if (nChunks <= 1)
        {
            body(0, begin, end);
            return 1;
        }

        // Precompute contiguous chunk boundaries on stack (zero heap allocation)
        size_t bounds[detail::ParallelForPool::kMaxChunks + 1];
        bounds[0] = begin;
        bounds[nChunks] = end;

        if (alignStep > 1 && count >= nChunks * alignStep)
        {
            const size_t totalBlocks = (count + alignStep - 1) / alignStep;
            const size_t baseBlocks = totalBlocks / nChunks;
            const size_t remBlocks = totalBlocks % nChunks;
            size_t curBlock = 0;
            for (size_t c = 0; c < nChunks; ++c)
            {
                bounds[c] = std::min(end, begin + curBlock * alignStep);
                curBlock += baseBlocks + (c < remBlocks ? 1 : 0);
            }
            bounds[nChunks] = end;
        }
        else
        {
            const size_t base = count / nChunks;
            const size_t rem = count % nChunks;
            size_t cur = begin;
            for (size_t c = 0; c < nChunks; ++c)
            {
                bounds[c] = cur;
                cur += base + (c < rem ? 1 : 0);
            }
            bounds[nChunks] = end;
        }

        detail::ParallelForPool::instance().dispatch(nChunks, [&](size_t chunkId) {
            const size_t cBegin = bounds[chunkId];
            const size_t cEnd = bounds[chunkId + 1];
            if (cBegin < cEnd)
            {
                body(chunkId, cBegin, cEnd);
            }
        });

        return nChunks;
    }

    // Convenience element-wise parallel-for invoking `body(i)` for i in [begin, end).
    template <typename ElemFunc>
    inline void parallelFor(size_t begin,
                            size_t end,
                            int requestedThreads,
                            const ElemFunc& body,
                            size_t minItemsPerChunk = 1)
    {
        parallelForRange(
            begin,
            end,
            requestedThreads,
            [&body](size_t /*chunkId*/, size_t cBegin, size_t cEnd) {
                for (size_t i = cBegin; i < cEnd; ++i)
                {
                    body(i);
                }
            },
            minItemsPerChunk);
    }
} // namespace minimalmatching
