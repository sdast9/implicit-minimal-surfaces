#pragma once
#include "geometrycentral/numerical/linear_algebra_utilities.h"
#include "utilities/large_buffer.h"
#include "utilities/parallel_for.h"

extern "C" {
#include "lobpcg.h"
#include "multivector.h"
#include "temp_multivector.h"
}

extern "C" {
BlopexInt zpotrf_(char* uplo, BlopexInt* n, komplex* a, BlopexInt* lda, BlopexInt* info);
BlopexInt zhegv_(BlopexInt* itype,
                 char* jobz,
                 char* uplo,
                 BlopexInt* n,
                 komplex* a,
                 BlopexInt* lda,
                 komplex* b,
                 BlopexInt* ldb,
                 double* w,
                 komplex* work,
                 BlopexInt* lwork,
                 double* rwork,
                 BlopexInt* info);
}

using Complex = std::complex<double>;
using ComplexVector = geometrycentral::Vector<Complex>;
using ComplexMatvec = std::function<ComplexVector(const ComplexVector&)>;
using ComplexMatvecInPlace = std::function<void(Eigen::Ref<const ComplexVector>, Eigen::Ref<ComplexVector>)>;

struct BlopexComplexVector
{
    minimalmatching::LargeBuffer<Complex> storage;
    size_t logicalSize = 0;
    int numThreads = 1;

    Complex* data() noexcept { return storage.data(); }
    const Complex* data() const noexcept { return storage.data(); }
    size_t size() const noexcept { return storage.size(); }

    Eigen::Map<ComplexVector> map() noexcept
    {
        return Eigen::Map<ComplexVector>(storage.data(), static_cast<Eigen::Index>(storage.size()));
    }
    Eigen::Map<const ComplexVector> map() const noexcept
    {
        return Eigen::Map<const ComplexVector>(storage.data(), static_cast<Eigen::Index>(storage.size()));
    }
};

struct BlopexMatvecOperator
{
    ComplexMatvec apply;
    ComplexMatvecInPlace applyInPlace;
};

static constexpr size_t kBlopexParallelMinSize = 100000;
static constexpr size_t kBlopexParallelClearMinSize = 100000;
static constexpr size_t kBlopexMinChunk = 16384;

static komplex toBlopex(Complex z)
{
    return komplex{z.real(), z.imag()};
}

static Complex fromBlopex(const komplex& z)
{
    return {z.real, z.imag};
}

static void* blopexCreateVector(void* sample)
{
    auto* sampleVector = static_cast<BlopexComplexVector*>(sample);
    const size_t n = sampleVector->logicalSize;
    auto* vec = new BlopexComplexVector();
    vec->logicalSize = n;
    vec->numThreads = sampleVector->numThreads;
    vec->storage.resize(n, /*zeroInit=*/true);
    return vec;
}

static BlopexInt blopexDestroyVector(void* vector)
{
    delete static_cast<BlopexComplexVector*>(vector);
    return 0;
}

static BlopexInt blopexInnerProd(void* x, void* y, void* result)
{
    const auto* xVec = static_cast<BlopexComplexVector*>(x);
    const auto* yVec = static_cast<BlopexComplexVector*>(y);
    const size_t n = xVec->size();
    const int nt = xVec->numThreads;

    // The BLOPEX temporary complex multivector calls InnerProd(y, x) when forming x^* y.
    if (nt != 1 && n >= kBlopexParallelMinSize)
    {
        const Complex* xp = xVec->data();
        const Complex* yp = yVec->data();
        const size_t nChunks = minimalmatching::computeParallelChunkCount(0, n, nt, kBlopexMinChunk);
        Complex partial[minimalmatching::detail::ParallelForPool::kMaxChunks];
        minimalmatching::parallelForRange(
            0, n, nt,
            [xp, yp, &partial](size_t tid, size_t b0, size_t b1) {
                double re = 0.0;
                double im = 0.0;
                for (size_t i = b0; i < b1; ++i)
                {
                    // conj(yp[i]) * xp[i]
                    const double xr = xp[i].real(), xi = xp[i].imag();
                    const double yr = yp[i].real(), yi = yp[i].imag();
                    re += yr * xr + yi * xi;
                    im += yr * xi - yi * xr;
                }
                partial[tid] = Complex(re, im);
            },
            kBlopexMinChunk, 8);
        Complex sum(0.0, 0.0);
        for (size_t tid = 0; tid < nChunks; ++tid) sum += partial[tid];
        *static_cast<komplex*>(result) = toBlopex(sum);
        return 0;
    }

    *static_cast<komplex*>(result) = toBlopex(yVec->map().dot(xVec->map()));
    return 0;
}

static BlopexInt blopexCopyVector(void* x, void* y)
{
    const auto* xVec = static_cast<BlopexComplexVector*>(x);
    auto* yVec = static_cast<BlopexComplexVector*>(y);
    const size_t n = xVec->size();
    const int nt = xVec->numThreads;
    if (yVec->size() != n) yVec->storage.resize(n, false);
    if (nt != 1 && n >= kBlopexParallelMinSize)
    {
        const Complex* src = xVec->data();
        Complex* dst = yVec->data();
        minimalmatching::parallelForRange(
            0, n, nt,
            [src, dst](size_t, size_t b0, size_t b1) {
                std::copy(src + b0, src + b1, dst + b0);
            },
            kBlopexMinChunk, 8);
        return 0;
    }
    std::copy(xVec->data(), xVec->data() + n, yVec->data());
    return 0;
}

static BlopexInt blopexClearVector(void* x)
{
    auto* xVec = static_cast<BlopexComplexVector*>(x);
    const size_t n = xVec->size();
    const int nt = xVec->numThreads;
    if (nt != 1 && n >= kBlopexParallelClearMinSize)
    {
        Complex* dst = xVec->data();
        minimalmatching::parallelForRange(
            0, n, nt,
            [dst](size_t, size_t b0, size_t b1) {
                std::fill(dst + b0, dst + b1, Complex(0.0, 0.0));
            },
            32768, 8);
        return 0;
    }
    std::fill(xVec->data(), xVec->data() + n, Complex(0.0, 0.0));
    return 0;
}

static BlopexInt blopexSetRandomValues(void* x, BlopexInt seed)
{
    auto* xVec = static_cast<BlopexComplexVector*>(x);
    Complex* dst = xVec->data();
    const size_t n = xVec->size();
    std::mt19937 rng(static_cast<unsigned int>(seed));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (size_t i = 0; i < n; ++i)
    {
        dst[i] = Complex(dist(rng), dist(rng));
    }
    return 0;
}

static BlopexInt blopexScaleVector(double alpha, void* x)
{
    auto* xVec = static_cast<BlopexComplexVector*>(x);
    const size_t n = xVec->size();
    const int nt = xVec->numThreads;
    if (nt != 1 && n >= kBlopexParallelMinSize)
    {
        Complex* dst = xVec->data();
        minimalmatching::parallelForRange(
            0, n, nt,
            [dst, alpha](size_t, size_t b0, size_t b1) {
                for (size_t i = b0; i < b1; ++i) dst[i] *= alpha;
            },
            kBlopexMinChunk, 8);
        return 0;
    }
    xVec->map() *= alpha;
    return 0;
}

static BlopexInt blopexAxpy(void* alpha, void* x, void* y)
{
    const Complex a = fromBlopex(*static_cast<komplex*>(alpha));
    const auto* xVec = static_cast<BlopexComplexVector*>(x);
    auto* yVec = static_cast<BlopexComplexVector*>(y);
    const size_t n = xVec->size();
    const int nt = xVec->numThreads;
    if (nt != 1 && n >= kBlopexParallelMinSize)
    {
        const Complex* xp = xVec->data();
        Complex* yp = yVec->data();
        minimalmatching::parallelForRange(
            0, n, nt,
            [xp, yp, a](size_t, size_t b0, size_t b1) {
                for (size_t i = b0; i < b1; ++i) yp[i] += a * xp[i];
            },
            kBlopexMinChunk, 8);
        return 0;
    }
    yVec->map() += a * xVec->map();
    return 0;
}

static BlopexInt blopexVectorSize(void* x)
{
    return static_cast<BlopexInt>(static_cast<BlopexComplexVector*>(x)->size());
}

static void blopexApplyMatvec(void* operatorData, void* x, void* y)
{
    const auto* op = static_cast<BlopexMatvecOperator*>(operatorData);
    auto* xMultivector = static_cast<mv_TempMultiVector*>(x);
    auto* yMultivector = static_cast<mv_TempMultiVector*>(y);

    BlopexInt iyActive = 0;
    for (BlopexInt ix = 0; ix < xMultivector->numVectors; ++ix)
    {
        if (xMultivector->mask != nullptr && xMultivector->mask[ix] == 0)
        {
            continue;
        }

        while (yMultivector->mask != nullptr &&
            iyActive < yMultivector->numVectors &&
            yMultivector->mask[iyActive] == 0)
        {
            ++iyActive;
        }

        assert(iyActive < yMultivector->numVectors);
        auto* xVector = static_cast<BlopexComplexVector*>(xMultivector->vector[ix]);
        auto* yVector = static_cast<BlopexComplexVector*>(yMultivector->vector[iyActive]);
        if (op->applyInPlace)
        {
            op->applyInPlace(xVector->map(), yVector->map());
        }
        else
        {
            ComplexVector xCopy = xVector->map();
            ComplexVector yRes = op->apply(xCopy);
            yVector->map() = yRes;
        }

        ++iyActive;
    }
}

static void blopexMultiVecMatComplex(void* x_,
                                     BlopexInt rGHeight,
                                     BlopexInt rHeight,
                                     BlopexInt rWidth,
                                     void* rVal,
                                     void* y_)
{
    auto* x = static_cast<mv_TempMultiVector*>(x_);
    auto* y = static_cast<mv_TempMultiVector*>(y_);
    const auto* r = static_cast<const komplex*>(rVal);

    std::vector<const Complex*> px;
    px.reserve(static_cast<size_t>(rHeight));
    for (BlopexInt ix = 0; ix < x->numVectors; ++ix)
    {
        if (x->mask == nullptr || x->mask[ix])
        {
            px.push_back(static_cast<const BlopexComplexVector*>(x->vector[ix])->data());
        }
    }
    std::vector<BlopexComplexVector*> py;
    py.reserve(static_cast<size_t>(rWidth));
    for (BlopexInt iy = 0; iy < y->numVectors; ++iy)
    {
        if (y->mask == nullptr || y->mask[iy])
        {
            py.push_back(static_cast<BlopexComplexVector*>(y->vector[iy]));
        }
    }
    if (py.empty()) return;

    const size_t n = py[0]->size();
    const int nt = py[0]->numThreads;
    const size_t mx = px.size();

    for (size_t j = 0; j < py.size(); ++j)
    {
        Complex* dst = py[j]->data();
        const komplex* colR = r + static_cast<BlopexInt>(j) * rGHeight;
        auto runRange = [&](size_t, size_t b0, size_t b1) {
            if (mx == 1)
            {
                const Complex c0 = fromBlopex(colR[0]);
                const Complex* s0 = px[0];
                for (size_t k = b0; k < b1; ++k) dst[k] = c0 * s0[k];
            }
            else if (mx == 2)
            {
                const Complex c0 = fromBlopex(colR[0]), c1 = fromBlopex(colR[1]);
                const Complex *s0 = px[0], *s1 = px[1];
                for (size_t k = b0; k < b1; ++k) dst[k] = c0 * s0[k] + c1 * s1[k];
            }
            else if (mx == 3)
            {
                const Complex c0 = fromBlopex(colR[0]), c1 = fromBlopex(colR[1]), c2 = fromBlopex(colR[2]);
                const Complex *s0 = px[0], *s1 = px[1], *s2 = px[2];
                for (size_t k = b0; k < b1; ++k) dst[k] = c0 * s0[k] + c1 * s1[k] + c2 * s2[k];
            }
            else
            {
                std::fill(dst + b0, dst + b1, Complex(0.0, 0.0));
                for (size_t i = 0; i < mx; ++i)
                {
                    const Complex ci = fromBlopex(colR[i]);
                    const Complex* si = px[i];
                    for (size_t k = b0; k < b1; ++k) dst[k] += ci * si[k];
                }
            }
        };
        if (nt != 1 && n >= kBlopexParallelMinSize)
        {
            minimalmatching::parallelForRange(0, n, nt, runRange, kBlopexMinChunk, 8);
        }
        else
        {
            runRange(0, 0, n);
        }
    }
}

static void blopexMultiVecMatDiagComplex(void* x_,
                                         BlopexInt* mask,
                                         BlopexInt nMask,
                                         void* diag,
                                         void* y_)
{
    auto* x = static_cast<mv_TempMultiVector*>(x_);
    auto* y = static_cast<mv_TempMultiVector*>(y_);
    const auto* dp = static_cast<const komplex*>(diag);

    std::vector<const Complex*> px;
    for (BlopexInt ix = 0; ix < x->numVectors; ++ix)
    {
        if (x->mask == nullptr || x->mask[ix])
            px.push_back(static_cast<const BlopexComplexVector*>(x->vector[ix])->data());
    }
    std::vector<BlopexComplexVector*> py;
    for (BlopexInt iy = 0; iy < y->numVectors; ++iy)
    {
        if (y->mask == nullptr || y->mask[iy])
            py.push_back(static_cast<BlopexComplexVector*>(y->vector[iy]));
    }
    std::vector<BlopexInt> activeIdx;
    for (BlopexInt k = 0; k < nMask; ++k)
    {
        if (mask == nullptr || mask[k]) activeIdx.push_back(k);
    }
    if (py.empty()) return;

    const size_t n = py[0]->size();
    const int nt = py[0]->numThreads;
    for (size_t j = 0; j < py.size(); ++j)
    {
        const Complex c = fromBlopex(dp[activeIdx[j]]);
        const Complex* src = px[j];
        Complex* dst = py[j]->data();
        auto runRange = [src, dst, c](size_t, size_t b0, size_t b1) {
            for (size_t k = b0; k < b1; ++k) dst[k] = c * src[k];
        };
        if (nt != 1 && n >= kBlopexParallelMinSize)
        {
            minimalmatching::parallelForRange(0, n, nt, runRange, kBlopexMinChunk, 8);
        }
        else
        {
            runRange(0, 0, n);
        }
    }
}

static void blopexSetRandomMultiVector(void* x_, BlopexInt seed)
{
    auto* x = static_cast<mv_TempMultiVector*>(x_);
    if (x == nullptr) return;
    // Stateless deterministic LCG per call: avoids temp_multivector.c's file-scope
    // `static unsigned long next` data race when multiple subject workers run concurrently.
    unsigned long state = static_cast<unsigned long>(static_cast<unsigned int>(seed));
    for (BlopexInt i = 0; i < x->numVectors; ++i)
    {
        if (x->mask == nullptr || x->mask[i])
        {
            state = state * 1103515245UL + 12345UL;
            const BlopexInt vecSeed = static_cast<BlopexInt>((static_cast<unsigned int>(state / 65536UL)) % 32768U);
            (x->interpreter->SetRandomValues)(x->vector[i], vecSeed);
        }
    }
}

static mv_InterfaceInterpreter makeBlopexComplexInterpreter()
{
    mv_InterfaceInterpreter interpreter{};

    interpreter.CreateVector = blopexCreateVector;
    interpreter.DestroyVector = blopexDestroyVector;
    interpreter.InnerProd = blopexInnerProd;
    interpreter.CopyVector = blopexCopyVector;
    interpreter.ClearVector = blopexClearVector;
    interpreter.SetRandomValues = blopexSetRandomValues;
    interpreter.ScaleVector = blopexScaleVector;
    interpreter.Axpy = blopexAxpy;
    interpreter.VectorSize = blopexVectorSize;

    interpreter.CreateMultiVector = mv_TempMultiVectorCreateFromSampleVector;
    interpreter.CopyCreateMultiVector = mv_TempMultiVectorCreateCopy;
    interpreter.DestroyMultiVector = mv_TempMultiVectorDestroy;
    interpreter.Width = mv_TempMultiVectorWidth;
    interpreter.Height = mv_TempMultiVectorHeight;
    interpreter.SetMask = mv_TempMultiVectorSetMask;
    interpreter.CopyMultiVector = mv_TempMultiVectorCopy;
    interpreter.ClearMultiVector = mv_TempMultiVectorClear;
    interpreter.SetRandomVectors = blopexSetRandomMultiVector;
    interpreter.MultiInnerProd = mv_TempMultiVectorByMultiVector_complex;
    interpreter.MultiInnerProdDiag = mv_TempMultiVectorByMultiVectorDiag_complex;
    interpreter.MultiVecMat = blopexMultiVecMatComplex;
    interpreter.MultiVecMatDiag = blopexMultiVecMatDiagComplex;
    interpreter.MultiAxpy = mv_TempMultiVectorAxpy_complex;
    interpreter.MultiXapy = mv_TempMultiVectorXapy_complex;
    interpreter.Eval = mv_TempMultiVectorEval;
    interpreter.MultiPrint = nullptr;

    return interpreter;
}

inline void smallestEigenvectorBLOPEXInPlaceRaw(const ComplexMatvecInPlace& energyMatvec,
                                                const ComplexMatvecInPlace& massMatvec,
                                                size_t n,
                                                size_t maxIterations,
                                                Complex* outResult,
                                                double tol = 1e-6,
                                                bool verbose = true,
                                                size_t blockSize = 1,
                                                int numThreads = 1,
                                                const ComplexMatvecInPlace& precondMatvec = ComplexMatvecInPlace{},
                                                const Complex* initialGuessData = nullptr,
                                                size_t initialGuessSize = 0)
{
    assert(n <= static_cast<size_t>(std::numeric_limits<BlopexInt>::max()));
    blockSize = std::max<size_t>(1, std::min(blockSize, n));
    assert(blockSize <= static_cast<size_t>(std::numeric_limits<BlopexInt>::max()));

    mv_InterfaceInterpreter interpreter = makeBlopexComplexInterpreter();
    // Sample carries only logicalSize & numThreads (zero backing allocation!)
    BlopexComplexVector sample;
    sample.logicalSize = n;
    sample.numThreads = numThreads;
    auto* multivectorData = static_cast<mv_TempMultiVector*>(
        mv_TempMultiVectorCreateFromSampleVector(&interpreter, static_cast<BlopexInt>(blockSize), &sample));

    bool usedInitialGuess = false;
    if (initialGuessData != nullptr && initialGuessSize == n)
    {
        Eigen::Map<const ComplexVector> guessMap(initialGuessData, static_cast<Eigen::Index>(n));
        if (guessMap.allFinite() && guessMap.squaredNorm() > 1e-24)
        {
            auto* v0 = static_cast<BlopexComplexVector*>(multivectorData->vector[0]);
            std::copy(initialGuessData, initialGuessData + n, v0->data());
            for (BlopexInt c = 1; c < static_cast<BlopexInt>(blockSize); ++c)
            {
                blopexSetRandomValues(multivectorData->vector[c], 1 + c);
            }
            usedInitialGuess = true;
        }
    }
    if (!usedInitialGuess)
    {
        blopexSetRandomMultiVector(multivectorData, 1);
    }

    mv_MultiVectorPtr x = mv_MultiVectorWrap(&interpreter, multivectorData, 1);

    BlopexMatvecOperator energyOperator{ComplexMatvec{}, energyMatvec};
    BlopexMatvecOperator massOperator{ComplexMatvec{}, massMatvec};
    BlopexMatvecOperator precondOperator{ComplexMatvec{}, precondMatvec};

    lobpcg_BLASLAPACKFunctions lapack{};
    lapack.zpotrf = zpotrf_;
    lapack.zhegv = zhegv_;

    lobpcg_Tolerance tolerance{};
    tolerance.absolute = tol;
    tolerance.relative = 1e-50;

    int iterations = 0;
    std::vector<komplex> lambda(blockSize);
    std::vector<double> residual(blockSize);

    lobpcg_solve_complex(
        x,
        &energyOperator,
        blopexApplyMatvec,
        massMatvec ? static_cast<void*>(&massOperator) : nullptr,
        massMatvec ? blopexApplyMatvec : nullptr,
        precondMatvec ? static_cast<void*>(&precondOperator) : nullptr,
        precondMatvec ? blopexApplyMatvec : nullptr,
        nullptr,
        lapack,
        tolerance,
        static_cast<int>(maxIterations),
        verbose ? 1 : 0,
        &iterations,
        lambda.data(),
        nullptr,
        0,
        residual.data(),
        nullptr,
        0);

    size_t bestIndex = 0;
    for (size_t i = 1; i < blockSize; ++i)
    {
        if (lambda[i].real < lambda[bestIndex].real)
        {
            bestIndex = i;
        }
    }

    auto* resultData = static_cast<mv_TempMultiVector*>(mv_MultiVectorGetData(x));
    const auto* bestVec = static_cast<const BlopexComplexVector*>(resultData->vector[bestIndex]);
    std::copy(bestVec->data(), bestVec->data() + n, outResult);
    mv_MultiVectorDestroy(x);

    if (verbose)
    {
        std::cerr << "BLOPEX block size: " << blockSize
            << "\tBLOPEX # iters: " << iterations
            << "\tBLOPEX smallest lambda: " << fromBlopex(lambda[bestIndex])
            << "\tBLOPEX residual: " << residual[bestIndex] << std::endl;
    }
}

inline ComplexVector smallestEigenvectorBLOPEXInPlace(const ComplexMatvecInPlace& energyMatvec,
                                                      const ComplexMatvecInPlace& massMatvec,
                                                      size_t n,
                                                      size_t maxIterations,
                                                      double tol = 1e-6,
                                                      bool verbose = true,
                                                      size_t blockSize = 1,
                                                      int numThreads = 1,
                                                      const ComplexMatvecInPlace& precondMatvec = ComplexMatvecInPlace{},
                                                      const ComplexVector* initialGuess = nullptr)
{
    ComplexVector result(static_cast<Eigen::Index>(n));
    smallestEigenvectorBLOPEXInPlaceRaw(
        energyMatvec, massMatvec, n, maxIterations, result.data(), tol, verbose, blockSize, numThreads,
        precondMatvec,
        initialGuess ? initialGuess->data() : nullptr,
        initialGuess ? static_cast<size_t>(initialGuess->size()) : 0);
    return result;
}

inline ComplexVector smallestEigenvectorBLOPEX(const ComplexMatvec& energyMatvec,
                                               const ComplexMatvec& massMatvec,
                                               size_t n,
                                               size_t maxIterations,
                                               double tol = 1e-6,
                                               bool verbose = true,
                                               size_t blockSize = 1,
                                               int numThreads = 1)
{
    ComplexMatvecInPlace energyInPlace = [&energyMatvec](Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y) {
        ComplexVector xCopy = x;
        y = energyMatvec(xCopy);
    };
    ComplexMatvecInPlace massInPlace;
    if (massMatvec)
    {
        massInPlace = [&massMatvec](Eigen::Ref<const ComplexVector> x, Eigen::Ref<ComplexVector> y) {
            ComplexVector xCopy = x;
            y = massMatvec(xCopy);
        };
    }
    return smallestEigenvectorBLOPEXInPlace(
        energyInPlace, massInPlace, n, maxIterations, tol, verbose, blockSize, numThreads);
}

inline ComplexVector smallestEigenvectorBLOPEX(const ComplexMatvec& energyMatvec,
                                               size_t n,
                                               size_t maxIterations,
                                               double tol = 1e-6,
                                               bool verbose = true,
                                               size_t blockSize = 8)
{
    return smallestEigenvectorBLOPEX(energyMatvec, ComplexMatvec{}, n, maxIterations, tol, verbose, blockSize);
}

inline ComplexVector smallestEigenvectorBLOPEX(SparseMatrix<Complex>& energyMatrix,
                                               SparseMatrix<Complex>& massMatrix,
                                               size_t maxIterations,
                                               double tol = 1e-6,
                                               bool verbose = true,
                                               size_t blockSize = 8)
{
    const size_t n = static_cast<size_t>(energyMatrix.rows());
    return smallestEigenvectorBLOPEX(
        [&energyMatrix](const ComplexVector& x) { return energyMatrix * x; },
        [&massMatrix](const ComplexVector& x) { return massMatrix * x; },
        n,
        maxIterations,
        tol,
        verbose,
        blockSize);
}
