// Copied from L-BFGS-Lite

#ifndef LBFGS_HPP
#define LBFGS_HPP

#include <Eigen/Eigen>
#include <cmath>
#include <algorithm>
#include <vector>
#include "utilities/large_buffer.h"
#include "utilities/parallel_for.h"

namespace lbfgs
{
    // ----------------------- Data Type Part -----------------------

    /**
     * L-BFGS optimization parameters.
     */
    struct lbfgs_parameter_t
    {
        /**
         * The number of corrections to approximate the inverse hessian matrix.
         *  The L-BFGS routine stores the computation results of previous m
         *  iterations to approximate the inverse hessian matrix of the current
         *  iteration. This parameter controls the size of the limited memories
         *  (corrections). The default value is 8. Values less than 3 are
         *  not recommended. Large values will result in excessive computing time.
         */
        int mem_size = 8;

        /**
         * Epsilon for grad convergence test. DO NOT USE IT in nonsmooth cases!
         *  Set it to 0.0 and use past-delta-based test for nonsmooth functions.
         *  This parameter determines the accuracy with which the solution is to
         *  be found. A minimization terminates when
         *      ||g(x)||_inf / max(1, ||x||_inf) < g_epsilon,
         *  where ||.||_inf is the infinity norm. The default value is 1.0e-5.
         *  This should be greater than 1.0e-6 in practice because L-BFGS does
         *  not directly reduce first-order residual. It still needs the function
         *  value which can be corrupted by machine_prec when ||g|| is small.
         */
        double g_epsilon = 1.0e-5;

        /**
         * Distance for delta-based convergence test.
         *  This parameter determines the distance, in iterations, to compute
         *  the rate of decrease of the cost function. If the value of this
         *  parameter is zero, the library does not perform the delta-based
         *  convergence test. The default value is 3.
         */
        int past = 3;

        /**
         * Delta for convergence test.
         *  This parameter determines the minimum rate of decrease of the
         *  cost function. The library stops iterations when the following
         *  condition is met:
         *      |f' - f| / max(1, |f|) < delta,
         *  where f' is the cost value of past iterations ago, and f is
         *  the cost value of the current iteration.
         *  The default value is 1.0e-6.
         */
        double delta = 1.0e-6;

        /**
         * The maximum number of iterations.
         *  The lbfgs_optimize() function terminates an minimization process with
         *  ::LBFGSERR_MAXIMUMITERATION status code when the iteration count
         *  exceedes this parameter. Setting this parameter to zero continues an
         *  minimization process until a convergence or error. The default value
         *  is 0.
         */
        int max_iterations = 0;

        /**
         * The maximum number of trials for the line search.
         *  This parameter controls the number of function and gradients evaluations
         *  per iteration for the line search routine. The default value is 64.
         */
        int max_linesearch = 64;

        /**
         * The minimum step of the line search routine.
         *  The default value is 1.0e-20. This value need not be modified unless
         *  the exponents are too large for the machine being used, or unless the
         *  problem is extremely badly scaled (in which case the exponents should
         *  be increased).
         */
        double min_step = 1.0e-20;

        /**
         * The maximum step of the line search.
         *  The default value is 1.0e+20. This value need not be modified unless
         *  the exponents are too large for the machine being used, or unless the
         *  problem is extremely badly scaled (in which case the exponents should
         *  be increased).
         */
        double max_step = 1.0e+20;

        /**
         * A parameter to control the accuracy of the line search routine.
         *  The default value is 1.0e-4. This parameter should be greater
         *  than zero and smaller than 1.0.
         */
        double f_dec_coeff = 1.0e-4;

        /**
         * A parameter to control the accuracy of the line search routine.
         *  The default value is 0.9. If the function and gradient
         *  evaluations are inexpensive with respect to the cost of the
         *  iteration (which is sometimes the case when solving very large
         *  problems) it may be advantageous to set this parameter to a small
         *  value. A typical small value is 0.1. This parameter should be
         *  greater than the f_dec_coeff parameter and smaller than 1.0.
         */
        double s_curv_coeff = 0.9;

        /**
         * A parameter to ensure the global convergence for nonconvex functions.
         *  The default value is 1.0e-6. The parameter performs the so called
         *  cautious update for L-BFGS, especially when the convergence is
         *  not sufficient. The parameter must be positive but might as well
         *  be less than 1.0e-3 in practice.
         */
        double cautious_factor = 1.0e-6;

        /**
         * The machine precision for floating-point values. The default is 1.0e-16.
         *  This parameter must be a positive value set by a client program to
         *  estimate the machine precision.
         */
        double machine_prec = 1.0e-16;

        /**
         * Number of threads for dense L-BFGS vector operations.
         *  1 = deterministic single-threaded, 0 = hardware concurrency.
         */
        int num_threads = 1;
    };

    /**
     * Return values of lbfgs_optimize().
     *  Roughly speaking, a negative value indicates an error.
     */
    enum
    {
        /** L-BFGS reaches convergence. */
        LBFGS_CONVERGENCE = 0,
        /** L-BFGS satisfies stopping criteria. */
        LBFGS_STOP,
        /** The iteration has been canceled by the monitor callback. */
        LBFGS_CANCELED,

        /** Unknown error. */
        LBFGSERR_UNKNOWNERROR = -1024,
        /** Invalid number of variables specified. */
        LBFGSERR_INVALID_N,
        /** Invalid parameter lbfgs_parameter_t::mem_size specified. */
        LBFGSERR_INVALID_MEMSIZE,
        /** Invalid parameter lbfgs_parameter_t::g_epsilon specified. */
        LBFGSERR_INVALID_GEPSILON,
        /** Invalid parameter lbfgs_parameter_t::past specified. */
        LBFGSERR_INVALID_TESTPERIOD,
        /** Invalid parameter lbfgs_parameter_t::delta specified. */
        LBFGSERR_INVALID_DELTA,
        /** Invalid parameter lbfgs_parameter_t::min_step specified. */
        LBFGSERR_INVALID_MINSTEP,
        /** Invalid parameter lbfgs_parameter_t::max_step specified. */
        LBFGSERR_INVALID_MAXSTEP,
        /** Invalid parameter lbfgs_parameter_t::f_dec_coeff specified. */
        LBFGSERR_INVALID_FDECCOEFF,
        /** Invalid parameter lbfgs_parameter_t::s_curv_coeff specified. */
        LBFGSERR_INVALID_SCURVCOEFF,
        /** Invalid parameter lbfgs_parameter_t::machine_prec specified. */
        LBFGSERR_INVALID_MACHINEPREC,
        /** Invalid parameter lbfgs_parameter_t::max_linesearch specified. */
        LBFGSERR_INVALID_MAXLINESEARCH,
        /** The function value became NaN or Inf. */
        LBFGSERR_INVALID_FUNCVAL,
        /** The line-search step became smaller than lbfgs_parameter_t::min_step. */
        LBFGSERR_MINIMUMSTEP,
        /** The line-search step became larger than lbfgs_parameter_t::max_step. */
        LBFGSERR_MAXIMUMSTEP,
        /** Line search reaches the maximum, assumptions not satisfied or precision not achievable.*/
        LBFGSERR_MAXIMUMLINESEARCH,
        /** The algorithm routine reaches the maximum number of iterations. */
        LBFGSERR_MAXIMUMITERATION,
        /** Relative search interval width is at least lbfgs_parameter_t::machine_prec. */
        LBFGSERR_WIDTHTOOSMALL,
        /** A logic error (negative line-search step) occurred. */
        LBFGSERR_INVALIDPARAMETERS,
        /** The current search direction increases the cost function value. */
        LBFGSERR_INCREASEGRADIENT,
    };

    /**
     * Callback interface to provide cost function and gradient evaluations.
     *
     *  The lbfgs_optimize() function call this function to obtain the values of cost
     *  function and its gradients when needed. A client program must implement
     *  this function to evaluate the values of the cost function and its
     *  gradients, given current values of variables.
     *
     *  @param  instance    The user data sent for lbfgs_optimize() function by the client.
     *  @param  x           The current values of variables.
     *  @param  g           The gradient vector. The callback function must compute
     *                      the gradient values for the current variables.
     *  @retval double      The value of the cost function for the current variables.
     */
    typedef double (*lbfgs_evaluate_t)(void *instance,
                                       const Eigen::VectorXd &x,
                                       Eigen::VectorXd &g);

    /**
     * Callback interface to provide an upper bound at the beginning of the current line search.
     *
     *  The lbfgs_optimize() function call this function to obtain the values of the
     *  upperbound of the stepsize to search in, provided with the beginning values of
     *  variables before the line search, and the current step vector (can be descent direction).
     *  A client program can implement this function for more efficient linesearch. Any step
     *  larger than this bound should not be considered. For example, it has a very large or even
     *  inf function value. Note that the function value at the provided bound should be FINITE!
     *  If it is not used, just set it nullptr.
     *
     *  @param  instance    The user data sent for lbfgs_optimize() function by the client.
     *  @param  xp          The values of variables before current line search.
     *  @param  d           The step vector. It can be the descent direction.
     *  @retval double      The upperboud of the step in current line search routine,
     *                      such that (stpbound * d) is the maximum reasonable step.
     */
    typedef double (*lbfgs_stepbound_t)(void *instance,
                                        const Eigen::VectorXd &xp,
                                        const Eigen::VectorXd &d);

    /**
     * Callback interface to monitor the progress of the minimization process.
     *
     *  The lbfgs_optimize() function call this function for each iteration. Implementing
     *  this function, a client program can store or display the current progress
     *  of the minimization process. If it is not used, just set it nullptr.
     *
     *  @param  instance    The user data sent for lbfgs_optimize() function by the client.
     *  @param  x           The current values of variables.
     *  @param  g           The current gradient values of variables.
     *  @param  fx          The current value of the cost function.
     *  @param  step        The line-search step used for this iteration.
     *  @param  k           The iteration count.
     *  @param  ls          The number of evaluations called for this iteration.
     *  @retval int         Zero to continue the minimization process. Returning a
     *                      non-zero value will cancel the minimization process.
     */
    typedef int (*lbfgs_progress_t)(void *instance,
                                    const Eigen::VectorXd &x,
                                    const Eigen::VectorXd &g,
                                    const double fx,
                                    const double step,
                                    const int k,
                                    const int ls);

    typedef double (*lbfgs_evaluate_raw_t)(void *instance,
                                           const double *x,
                                           double *g,
                                           int n);

    typedef int (*lbfgs_progress_raw_t)(void *instance,
                                        const double *x,
                                        const double *g,
                                        int n,
                                        const double fx,
                                        const double step,
                                        const int k,
                                        const int ls);

    /**
     * Callback data struct
     */
    struct callback_data_t
    {
        void *instance = nullptr;
        lbfgs_evaluate_t proc_evaluate = nullptr;
        lbfgs_stepbound_t proc_stepbound = nullptr;
        lbfgs_progress_t proc_progress = nullptr;
    };

    struct callback_data_raw_t
    {
        void *instance = nullptr;
        lbfgs_evaluate_raw_t proc_evaluate = nullptr;
        lbfgs_progress_raw_t proc_progress = nullptr;
    };

    // ----------------------- Parallel Dense Vector Helpers -----------------------
    namespace detail
    {
        static constexpr size_t kLbfgsParallelMinSize = 65536;
        static constexpr size_t kLbfgsMinChunk = 32768;

        inline bool useParallel(int n, int numThreads)
        {
            return numThreads != 1 && static_cast<size_t>(n) >= kLbfgsParallelMinSize;
        }

        inline double par_dot(const double* a, const double* b, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                return Eigen::Map<const Eigen::VectorXd>(a, n).dot(Eigen::Map<const Eigen::VectorXd>(b, n));
            }
            const size_t nChunks = minimalmatching::computeParallelChunkCount(0, N, nt, kLbfgsMinChunk);
            double partial[minimalmatching::detail::ParallelForPool::kMaxChunks];
            minimalmatching::parallelForRange(
                0, N, nt,
                [a, b, &partial](size_t tid, size_t b0, size_t b1) {
                    double s = 0.0;
                    for (size_t i = b0; i < b1; ++i) s += a[i] * b[i];
                    partial[tid] = s;
                },
                kLbfgsMinChunk, 16);
            double sum = 0.0;
            for (size_t tid = 0; tid < nChunks; ++tid) sum += partial[tid];
            return sum;
        }

        inline void par_axpy_out(double* dst, const double* xp, double alpha, const double* s, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                Eigen::Map<Eigen::VectorXd>(dst, n) =
                    Eigen::Map<const Eigen::VectorXd>(xp, n) + alpha * Eigen::Map<const Eigen::VectorXd>(s, n);
                return;
            }
            minimalmatching::parallelForRange(
                0, N, nt,
                [dst, xp, s, alpha](size_t, size_t b0, size_t b1) {
                    for (size_t i = b0; i < b1; ++i) dst[i] = xp[i] + alpha * s[i];
                },
                kLbfgsMinChunk, 16);
        }

        inline void par_copy2(double* dst1, const double* src1, double* dst2, const double* src2, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                std::copy(src1, src1 + N, dst1);
                std::copy(src2, src2 + N, dst2);
                return;
            }
            minimalmatching::parallelForRange(
                0, N, nt,
                [dst1, src1, dst2, src2](size_t, size_t b0, size_t b1) {
                    std::copy(src1 + b0, src1 + b1, dst1 + b0);
                    std::copy(src2 + b0, src2 + b1, dst2 + b0);
                },
                kLbfgsMinChunk, 16);
        }

        inline void par_neg(double* dst, const double* src, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                Eigen::Map<Eigen::VectorXd>(dst, n) = -Eigen::Map<const Eigen::VectorXd>(src, n);
                return;
            }
            minimalmatching::parallelForRange(
                0, N, nt,
                [dst, src](size_t, size_t b0, size_t b1) {
                    for (size_t i = b0; i < b1; ++i) dst[i] = -src[i];
                },
                kLbfgsMinChunk, 16);
        }

        inline void par_infnorms(const double* g, const double* x, int n, int nt, double& gInf, double& xInf)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                gInf = Eigen::Map<const Eigen::VectorXd>(g, n).cwiseAbs().maxCoeff();
                xInf = Eigen::Map<const Eigen::VectorXd>(x, n).cwiseAbs().maxCoeff();
                return;
            }
            const size_t nChunks = minimalmatching::computeParallelChunkCount(0, N, nt, kLbfgsMinChunk);
            double maxG[minimalmatching::detail::ParallelForPool::kMaxChunks];
            double maxX[minimalmatching::detail::ParallelForPool::kMaxChunks];
            minimalmatching::parallelForRange(
                0, N, nt,
                [g, x, &maxG, &maxX](size_t tid, size_t b0, size_t b1) {
                    double mg = 0.0, mx = 0.0;
                    for (size_t i = b0; i < b1; ++i)
                    {
                        double ag = std::fabs(g[i]);
                        double ax = std::fabs(x[i]);
                        if (ag > mg) mg = ag;
                        if (ax > mx) mx = ax;
                    }
                    maxG[tid] = mg;
                    maxX[tid] = mx;
                },
                kLbfgsMinChunk, 16);
            gInf = 0.0;
            xInf = 0.0;
            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                if (maxG[tid] > gInf) gInf = maxG[tid];
                if (maxX[tid] > xInf) xInf = maxX[tid];
            }
        }

        inline void par_update_sy_and_d(double* sCol,
                                        double* yCol,
                                        double* d,
                                        const double* x,
                                        const double* xp,
                                        const double* g,
                                        const double* gp,
                                        int n,
                                        int nt,
                                        double& ys,
                                        double& yy,
                                        double& ss,
                                        double& gpSqNorm)
        {
            const size_t N = static_cast<size_t>(n);
            const size_t nChunks = useParallel(n, nt)
                ? minimalmatching::computeParallelChunkCount(0, N, nt, kLbfgsMinChunk)
                : 1;
            double pYS[minimalmatching::detail::ParallelForPool::kMaxChunks];
            double pYY[minimalmatching::detail::ParallelForPool::kMaxChunks];
            double pSS[minimalmatching::detail::ParallelForPool::kMaxChunks];
            double pGP[minimalmatching::detail::ParallelForPool::kMaxChunks];
            auto body = [&](size_t tid, size_t b0, size_t b1) {
                double lYS = 0.0, lYY = 0.0, lSS = 0.0, lGP = 0.0;
                for (size_t i = b0; i < b1; ++i)
                {
                    const double si = x[i] - xp[i];
                    const double gi = g[i];
                    const double gpi = gp[i];
                    const double yi = gi - gpi;
                    sCol[i] = si;
                    yCol[i] = yi;
                    d[i] = -gi;
                    lYS += yi * si;
                    lYY += yi * yi;
                    lSS += si * si;
                    lGP += gpi * gpi;
                }
                pYS[tid] = lYS;
                pYY[tid] = lYY;
                pSS[tid] = lSS;
                pGP[tid] = lGP;
            };
            if (nChunks > 1)
            {
                minimalmatching::parallelForRange(0, N, nt, body, kLbfgsMinChunk, 16);
            }
            else
            {
                body(0, 0, N);
            }
            ys = yy = ss = gpSqNorm = 0.0;
            for (size_t tid = 0; tid < nChunks; ++tid)
            {
                ys += pYS[tid];
                yy += pYY[tid];
                ss += pSS[tid];
                gpSqNorm += pGP[tid];
            }
        }

        inline double par_axpy_dot(double* d, double alpha, const double* addVec, const double* dotVec, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            const size_t nChunks = useParallel(n, nt)
                ? minimalmatching::computeParallelChunkCount(0, N, nt, kLbfgsMinChunk)
                : 1;
            double partial[minimalmatching::detail::ParallelForPool::kMaxChunks];
            auto body = [&](size_t tid, size_t b0, size_t b1) {
                double acc = 0.0;
                for (size_t i = b0; i < b1; ++i)
                {
                    const double di = d[i] + alpha * addVec[i];
                    d[i] = di;
                    acc += dotVec[i] * di;
                }
                partial[tid] = acc;
            };
            if (nChunks > 1)
            {
                minimalmatching::parallelForRange(0, N, nt, body, kLbfgsMinChunk, 16);
            }
            else
            {
                body(0, 0, N);
            }
            double sum = 0.0;
            for (size_t tid = 0; tid < nChunks; ++tid) sum += partial[tid];
            return sum;
        }

        inline double par_axpy_scale_dot(double* d,
                                         double alpha,
                                         const double* addVec,
                                         double scale,
                                         const double* dotVec,
                                         int n,
                                         int nt)
        {
            const size_t N = static_cast<size_t>(n);
            const size_t nChunks = useParallel(n, nt)
                ? minimalmatching::computeParallelChunkCount(0, N, nt, kLbfgsMinChunk)
                : 1;
            double partial[minimalmatching::detail::ParallelForPool::kMaxChunks];
            auto body = [&](size_t tid, size_t b0, size_t b1) {
                double acc = 0.0;
                for (size_t i = b0; i < b1; ++i)
                {
                    const double di = scale * (d[i] + alpha * addVec[i]);
                    d[i] = di;
                    acc += dotVec[i] * di;
                }
                partial[tid] = acc;
            };
            if (nChunks > 1)
            {
                minimalmatching::parallelForRange(0, N, nt, body, kLbfgsMinChunk, 16);
            }
            else
            {
                body(0, 0, N);
            }
            double sum = 0.0;
            for (size_t tid = 0; tid < nChunks; ++tid) sum += partial[tid];
            return sum;
        }

        inline void par_axpy(double* d, double alpha, const double* addVec, int n, int nt)
        {
            const size_t N = static_cast<size_t>(n);
            if (!useParallel(n, nt))
            {
                Eigen::Map<Eigen::VectorXd>(d, n) += alpha * Eigen::Map<const Eigen::VectorXd>(addVec, n);
                return;
            }
            minimalmatching::parallelForRange(
                0, N, nt,
                [d, addVec, alpha](size_t, size_t b0, size_t b1) {
                    for (size_t i = b0; i < b1; ++i) d[i] += alpha * addVec[i];
                },
                kLbfgsMinChunk, 16);
        }
    } // namespace detail

    // ----------------------- L-BFGS Part -----------------------

    /**
     * Line search method for smooth or nonsmooth functions.
     *  This function performs line search to find a point that satisfy
     *  both the Armijo condition and the weak Wolfe condition. It is
     *  as robust as the backtracking line search but further applies
     *  to continuous and piecewise smooth functions where the strong
     *  Wolfe condition usually does not hold.
     *
     *  @see
     *      Adrian S. Lewis and Michael L. Overton. Nonsmooth optimization
     *      via quasi-Newton methods. Mathematical Programming, Vol 141,
     *      No 1, pp. 135-163, 2013.
     */
    inline int line_search_lewisoverton_raw(double *x,
                                            int n,
                                            double &f,
                                            double *g,
                                            double &stp,
                                            const double *s,
                                            const double *xp,
                                            const double *gp,
                                            const double stpmin,
                                            const double stpmax,
                                            const callback_data_raw_t &cd,
                                            const lbfgs_parameter_t &param)
    {
        int count = 0;
        bool brackt = false, touched = false;
        double finit, dginit, dgtest, dstest;
        double mu = 0.0, nu = stpmax;

        if (!(stp > 0.0)) return LBFGSERR_INVALIDPARAMETERS;

        const int nt = param.num_threads;
        dginit = detail::par_dot(gp, s, n, nt);
        if (0.0 < dginit) return LBFGSERR_INCREASEGRADIENT;

        finit = f;
        dgtest = param.f_dec_coeff * dginit;
        dstest = param.s_curv_coeff * dginit;

        while (true)
        {
            detail::par_axpy_out(x, xp, stp, s, n, nt);
            f = cd.proc_evaluate(cd.instance, x, g, n);
            ++count;

            if (std::isinf(f) || std::isnan(f)) return LBFGSERR_INVALID_FUNCVAL;
            if (f > finit + stp * dgtest)
            {
                nu = stp;
                brackt = true;
            }
            else
            {
                if (detail::par_dot(g, s, n, nt) < dstest) mu = stp;
                else return count;
            }
            if (param.max_linesearch <= count) return LBFGSERR_MAXIMUMLINESEARCH;
            if (brackt && (nu - mu) < param.machine_prec * nu) return LBFGSERR_WIDTHTOOSMALL;

            if (brackt) stp = 0.5 * (mu + nu);
            else stp *= 2.0;

            if (stp < stpmin) return LBFGSERR_MINIMUMSTEP;
            if (stp > stpmax)
            {
                if (touched) return LBFGSERR_MAXIMUMSTEP;
                touched = true;
                stp = stpmax;
            }
        }
    }

    inline int lbfgs_optimize_raw(double *x,
                                  int n,
                                  double &f,
                                  lbfgs_evaluate_raw_t proc_evaluate,
                                  lbfgs_progress_raw_t proc_progress,
                                  void *instance,
                                  const lbfgs_parameter_t &param)
    {
        int ret, i, j, k, ls, end, bound;
        double step, step_min, step_max, fx, ys, yy;
        double gnorm_inf, xnorm_inf, beta, rate, cau;

        const int m = param.mem_size;
        if (n <= 0) return LBFGSERR_INVALID_N;
        if (m <= 0) return LBFGSERR_INVALID_MEMSIZE;
        if (param.g_epsilon < 0.0) return LBFGSERR_INVALID_GEPSILON;
        if (param.past < 0) return LBFGSERR_INVALID_TESTPERIOD;
        if (param.delta < 0.0) return LBFGSERR_INVALID_DELTA;
        if (param.min_step < 0.0) return LBFGSERR_INVALID_MINSTEP;
        if (param.max_step < param.min_step) return LBFGSERR_INVALID_MAXSTEP;
        if (!(param.f_dec_coeff > 0.0 && param.f_dec_coeff < 1.0)) return LBFGSERR_INVALID_FDECCOEFF;
        if (!(param.s_curv_coeff < 1.0 && param.s_curv_coeff > param.f_dec_coeff)) return LBFGSERR_INVALID_SCURVCOEFF;
        if (!(param.machine_prec > 0.0)) return LBFGSERR_INVALID_MACHINEPREC;
        if (param.max_linesearch <= 0) return LBFGSERR_INVALID_MAXLINESEARCH;

        // All internal vectors use LargeBuffer (mmap/munmap >= 4 MiB) for instant OS page reclamation
        minimalmatching::LargeBuffer<double> xp(static_cast<size_t>(n), false);
        minimalmatching::LargeBuffer<double> g(static_cast<size_t>(n), false);
        minimalmatching::LargeBuffer<double> gp(static_cast<size_t>(n), false);
        minimalmatching::LargeBuffer<double> d(static_cast<size_t>(n), false);
        Eigen::VectorXd pf(std::max(1, param.past));

        Eigen::VectorXd lm_alpha = Eigen::VectorXd::Zero(m);
        std::vector<minimalmatching::LargeBuffer<double>> lm_s(static_cast<size_t>(m));
        std::vector<minimalmatching::LargeBuffer<double>> lm_y(static_cast<size_t>(m));
        for (int idx = 0; idx < m; ++idx)
        {
            lm_s[static_cast<size_t>(idx)].resize(static_cast<size_t>(n), true);
            lm_y[static_cast<size_t>(idx)].resize(static_cast<size_t>(n), true);
        }
        Eigen::VectorXd lm_ys = Eigen::VectorXd::Zero(m);

        callback_data_raw_t cd;
        cd.instance = instance;
        cd.proc_evaluate = proc_evaluate;
        cd.proc_progress = proc_progress;

        fx = cd.proc_evaluate(cd.instance, x, g.data(), n);
        pf(0) = fx;

        const int nt = param.num_threads;
        detail::par_neg(d.data(), g.data(), n, nt);
        detail::par_infnorms(g.data(), x, n, nt, gnorm_inf, xnorm_inf);

        if (gnorm_inf / std::max(1.0, xnorm_inf) <= param.g_epsilon)
        {
            ret = LBFGS_CONVERGENCE;
        }
        else
        {
            step = 1.0 / std::sqrt(detail::par_dot(d.data(), d.data(), n, nt));
            k = 1;
            end = 0;
            bound = 0;

            while (true)
            {
                detail::par_copy2(xp.data(), x, gp.data(), g.data(), n, nt);
                step_min = param.min_step;
                step_max = param.max_step;
                step = step < step_max ? step : 0.5 * step_max;

                ls = line_search_lewisoverton_raw(x, n, fx, g.data(), step, d.data(), xp.data(), gp.data(),
                                                  step_min, step_max, cd, param);
                if (ls < 0)
                {
                    detail::par_copy2(x, xp.data(), g.data(), gp.data(), n, nt);
                    ret = ls;
                    break;
                }

                if (cd.proc_progress)
                {
                    if (cd.proc_progress(cd.instance, x, g.data(), n, fx, step, k, ls))
                    {
                        ret = LBFGS_CANCELED;
                        break;
                    }
                }

                detail::par_infnorms(g.data(), x, n, nt, gnorm_inf, xnorm_inf);
                if (gnorm_inf / std::max(1.0, xnorm_inf) < param.g_epsilon)
                {
                    ret = LBFGS_CONVERGENCE;
                    break;
                }

                if (0 < param.past)
                {
                    if (param.past <= k)
                    {
                        rate = std::fabs(pf(k % param.past) - fx) / std::max(1.0, std::fabs(fx));
                        if (rate < param.delta)
                        {
                            ret = LBFGS_STOP;
                            break;
                        }
                    }
                    pf(k % param.past) = fx;
                }

                if (param.max_iterations != 0 && param.max_iterations <= k)
                {
                    ret = LBFGSERR_MAXIMUMITERATION;
                    break;
                }

                ++k;

                double ss = 0.0, gpSqNorm = 0.0;
                detail::par_update_sy_and_d(
                    lm_s[static_cast<size_t>(end)].data(),
                    lm_y[static_cast<size_t>(end)].data(),
                    d.data(),
                    x,
                    xp.data(),
                    g.data(),
                    gp.data(),
                    n,
                    nt,
                    ys,
                    yy,
                    ss,
                    gpSqNorm);
                lm_ys(end) = ys;

                cau = ss * std::sqrt(gpSqNorm) * param.cautious_factor;
                if (ys > cau)
                {
                    ++bound;
                    bound = m < bound ? m : bound;
                    end = (end + 1) % m;

                    j = (end + m - 1) % m;
                    double curDot = detail::par_dot(lm_s[static_cast<size_t>(j)].data(), d.data(), n, nt);
                    for (i = 0; i < bound; ++i)
                    {
                        lm_alpha(j) = curDot / lm_ys(j);
                        const double negAlpha = -lm_alpha(j);
                        if (i + 1 < bound)
                        {
                            const int jNext = (j + m - 1) % m;
                            curDot = detail::par_axpy_dot(
                                d.data(), negAlpha, lm_y[static_cast<size_t>(j)].data(),
                                lm_s[static_cast<size_t>(jNext)].data(), n, nt);
                            j = jNext;
                        }
                        else
                        {
                            curDot = detail::par_axpy_scale_dot(
                                d.data(), negAlpha, lm_y[static_cast<size_t>(j)].data(),
                                ys / yy, lm_y[static_cast<size_t>(j)].data(), n, nt);
                        }
                    }

                    for (i = 0; i < bound; ++i)
                    {
                        beta = curDot / lm_ys(j);
                        const double coeff = lm_alpha(j) - beta;
                        if (i + 1 < bound)
                        {
                            const int jNext = (j + 1) % m;
                            curDot = detail::par_axpy_dot(
                                d.data(), coeff, lm_s[static_cast<size_t>(j)].data(),
                                lm_y[static_cast<size_t>(jNext)].data(), n, nt);
                            j = jNext;
                        }
                        else
                        {
                            detail::par_axpy(d.data(), coeff, lm_s[static_cast<size_t>(j)].data(), n, nt);
                            j = (j + 1) % m;
                        }
                    }
                }
                step = 1.0;
            }
        }

        f = fx;
        return ret;
    }

    inline int line_search_lewisoverton(Eigen::VectorXd &x,
                                        double &f,
                                        Eigen::VectorXd &g,
                                        double &stp,
                                        const double *s,
                                        const double *xp,
                                        const double *gp,
                                        const double stpmin,
                                        const double stpmax,
                                        const callback_data_t &cd,
                                        const lbfgs_parameter_t &param)
    {
        int count = 0;
        bool brackt = false, touched = false;
        double finit, dginit, dgtest, dstest;
        double mu = 0.0, nu = stpmax;

        /* Check the input parameters for errors. */
        if (!(stp > 0.0))
        {
            return LBFGSERR_INVALIDPARAMETERS;
        }

        const int n = static_cast<int>(x.size());
        const int nt = param.num_threads;

        /* Compute the initial gradient in the search direction. */
        dginit = detail::par_dot(gp, s, n, nt);

        /* Make sure that s points to a descent direction. */
        if (0.0 < dginit)
        {
            return LBFGSERR_INCREASEGRADIENT;
        }

        /* The initial value of the cost function. */
        finit = f;
        dgtest = param.f_dec_coeff * dginit;
        dstest = param.s_curv_coeff * dginit;

        while (true)
        {
            detail::par_axpy_out(x.data(), xp, stp, s, n, nt);

            /* Evaluate the function and gradient values. */
            f = cd.proc_evaluate(cd.instance, x, g);
            ++count;

            /* Test for errors. */
            if (std::isinf(f) || std::isnan(f))
            {
                return LBFGSERR_INVALID_FUNCVAL;
            }
            /* Check the Armijo condition. */
            if (f > finit + stp * dgtest)
            {
                nu = stp;
                brackt = true;
            }
            else
            {
                /* Check the weak Wolfe condition. */
                if (detail::par_dot(g.data(), s, n, nt) < dstest)
                {
                    mu = stp;
                }
                else
                {
                    return count;
                }
            }
            if (param.max_linesearch <= count)
            {
                /* Maximum number of iteration. */
                return LBFGSERR_MAXIMUMLINESEARCH;
            }
            if (brackt && (nu - mu) < param.machine_prec * nu)
            {
                /* Relative interval width is at least machine_prec. */
                return LBFGSERR_WIDTHTOOSMALL;
            }

            if (brackt)
            {
                stp = 0.5 * (mu + nu);
            }
            else
            {
                stp *= 2.0;
            }

            if (stp < stpmin)
            {
                /* The step is the minimum value. */
                return LBFGSERR_MINIMUMSTEP;
            }
            if (stp > stpmax)
            {
                if (touched)
                {
                    /* The step is the maximum value. */
                    return LBFGSERR_MAXIMUMSTEP;
                }
                else
                {
                    /* The maximum value should be tried once. */
                    touched = true;
                    stp = stpmax;
                }
            }
        }
    }

    /**
     * Start a L-BFGS optimization.
     * Assumptions: 1. f(x) is either C2 or C0 but piecewise C2;
     *              2. f(x) is lower bounded;
     *              3. f(x) has bounded level sets;
     *              4. g(x) is either the gradient or subgradient;
     *              5. The gradient exists at the initial guess x0.
     * A user must implement a function compatible with ::lbfgs_evaluate_t (evaluation
     * callback) and pass the pointer to the callback function to lbfgs_optimize()
     * arguments. Similarly, a user can implement a function compatible with
     * ::lbfgs_stepbound_t to provide an external upper bound for stepsize, and
     * ::lbfgs_progress_t (progress callback) to obtain the current progress
     * (e.g., variables, function, and gradient, etc) and to cancel the iteration
     * process if necessary. Implementation of the stepbound and the progress callback
     * is optional: a user can pass nullptr if progress notification is not necessary.
     *
     *
     *  @param  x               The vector of decision variables.
     *                          THE INITIAL GUESS x0 SHOULD BE SET BEFORE THE CALL!
     *                          A client program can receive decision variables
     *                          through this vector, at which the cost and its
     *                          gradient are queried during minimization.
     *  @param  f               The ref to the variable that receives the final
     *                          value of the cost function for the variables.
     *  @param  proc_evaluate   The callback function to provide function f(x) and
     *                          gradient g(x) evaluations given a current values of
     *                          variables x. A client program must implement a
     *                          callback function compatible with lbfgs_evaluate_t
     *                          and pass the pointer to the callback function.
     *  @param  proc_stepbound  The callback function to provide values of the
     *                          upperbound of the stepsize to search in, provided
     *                          with the beginning values of variables before the
     *                          line search, and the current step vector (can be
     *                          negative gradient). A client program can implement
     *                          this function for more efficient linesearch. If it is
     *                          not used, just set it nullptr.
     *  @param  proc_progress   The callback function to receive the progress
     *                          (the number of iterations, the current value of
     *                          the cost function) of the minimization
     *                          process. This argument can be set to nullptr if
     *                          a progress report is unnecessary.
     *  @param  instance        A user data pointer for client programs. The callback
     *                          functions will receive the value of this argument.
     *  @param  param           The parameters for L-BFGS optimization.
     *  @retval int             The status code. This function returns a nonnegative
     *                          integer if the minimization process terminates without
     *                          an error. A negative integer indicates an error.
     */
    inline int lbfgs_optimize(Eigen::VectorXd &x,
                              double &f,
                              lbfgs_evaluate_t proc_evaluate,
                              lbfgs_stepbound_t proc_stepbound,
                              lbfgs_progress_t proc_progress,
                              void *instance,
                              const lbfgs_parameter_t &param)
    {
        int ret, i, j, k, ls, end, bound;
        double step, step_min, step_max, fx, ys, yy;
        double gnorm_inf, xnorm_inf, beta, rate, cau;

        const int n = x.size();
        const int m = param.mem_size;

        /* Check the input parameters for errors. */
        if (n <= 0)
        {
            return LBFGSERR_INVALID_N;
        }
        if (m <= 0)
        {
            return LBFGSERR_INVALID_MEMSIZE;
        }
        if (param.g_epsilon < 0.0)
        {
            return LBFGSERR_INVALID_GEPSILON;
        }
        if (param.past < 0)
        {
            return LBFGSERR_INVALID_TESTPERIOD;
        }
        if (param.delta < 0.0)
        {
            return LBFGSERR_INVALID_DELTA;
        }
        if (param.min_step < 0.0)
        {
            return LBFGSERR_INVALID_MINSTEP;
        }
        if (param.max_step < param.min_step)
        {
            return LBFGSERR_INVALID_MAXSTEP;
        }
        if (!(param.f_dec_coeff > 0.0 &&
              param.f_dec_coeff < 1.0))
        {
            return LBFGSERR_INVALID_FDECCOEFF;
        }
        if (!(param.s_curv_coeff < 1.0 &&
              param.s_curv_coeff > param.f_dec_coeff))
        {
            return LBFGSERR_INVALID_SCURVCOEFF;
        }
        if (!(param.machine_prec > 0.0))
        {
            return LBFGSERR_INVALID_MACHINEPREC;
        }
        if (param.max_linesearch <= 0)
        {
            return LBFGSERR_INVALID_MAXLINESEARCH;
        }

        /* Prepare intermediate variables (mmap-backed for large n so pages return immediately on exit). */
        minimalmatching::LargeBuffer<double> xp(static_cast<size_t>(n), false);
        Eigen::VectorXd g(n);
        minimalmatching::LargeBuffer<double> gp(static_cast<size_t>(n), false);
        minimalmatching::LargeBuffer<double> d(static_cast<size_t>(n), false);
        Eigen::VectorXd pf(std::max(1, param.past));

        /* Initialize the limited memory. */
        Eigen::VectorXd lm_alpha = Eigen::VectorXd::Zero(m);
        std::vector<minimalmatching::LargeBuffer<double>> lm_s(static_cast<size_t>(m));
        std::vector<minimalmatching::LargeBuffer<double>> lm_y(static_cast<size_t>(m));
        for (int idx = 0; idx < m; ++idx)
        {
            lm_s[static_cast<size_t>(idx)].resize(static_cast<size_t>(n), true);
            lm_y[static_cast<size_t>(idx)].resize(static_cast<size_t>(n), true);
        }
        Eigen::VectorXd lm_ys = Eigen::VectorXd::Zero(m);

        /* Construct a callback data. */
        callback_data_t cd;
        cd.instance = instance;
        cd.proc_evaluate = proc_evaluate;
        cd.proc_stepbound = proc_stepbound;
        cd.proc_progress = proc_progress;

        /* Evaluate the function value and its gradient. */
        fx = cd.proc_evaluate(cd.instance, x, g);

        /* Store the initial value of the cost function. */
        pf(0) = fx;

        const int nt = param.num_threads;

        /*
        Compute the direction;
        we assume the initial hessian matrix H_0 as the identity matrix.
        */
        detail::par_neg(d.data(), g.data(), n, nt);

        /*
        Make sure that the initial variables are not a stationary point.
        */
        detail::par_infnorms(g.data(), x.data(), n, nt, gnorm_inf, xnorm_inf);

        if (gnorm_inf / std::max(1.0, xnorm_inf) <= param.g_epsilon)
        {
            /* The initial guess is already a stationary point. */
            ret = LBFGS_CONVERGENCE;
        }
        else
        {
            /*
            Compute the initial step:
            */
            step = 1.0 / std::sqrt(detail::par_dot(d.data(), d.data(), n, nt));

            k = 1;
            end = 0;
            bound = 0;

            while (true)
            {
                /* Store the current position and gradient vectors. */
                detail::par_copy2(xp.data(), x.data(), gp.data(), g.data(), n, nt);

                /* If the step bound can be provided dynamically, then apply it. */
                step_min = param.min_step;
                step_max = param.max_step;
                if (cd.proc_stepbound)
                {
                    Eigen::VectorXd xpVec = Eigen::Map<const Eigen::VectorXd>(xp.data(), n);
                    Eigen::VectorXd dVec = Eigen::Map<const Eigen::VectorXd>(d.data(), n);
                    step_max = cd.proc_stepbound(cd.instance, xpVec, dVec);
                    step_max = step_max < param.max_step ? step_max : param.max_step;
                }
                step = step < step_max ? step : 0.5 * step_max;

                /* Search for an optimal step. */
                ls = line_search_lewisoverton(x, fx, g, step, d.data(), xp.data(), gp.data(), step_min, step_max, cd, param);

                if (ls < 0)
                {
                    /* Revert to the previous point. */
                    detail::par_copy2(x.data(), xp.data(), g.data(), gp.data(), n, nt);
                    ret = ls;
                    break;
                }

                /* Report the progress. */
                if (cd.proc_progress)
                {
                    if (cd.proc_progress(cd.instance, x, g, fx, step, k, ls))
                    {
                        ret = LBFGS_CANCELED;
                        break;
                    }
                }

                /*
                Convergence test.
                The criterion is given by the following formula:
                ||g(x)||_inf / max(1, ||x||_inf) < g_epsilon
                */
                detail::par_infnorms(g.data(), x.data(), n, nt, gnorm_inf, xnorm_inf);
                if (gnorm_inf / std::max(1.0, xnorm_inf) < param.g_epsilon)
                {
                    /* Convergence. */
                    ret = LBFGS_CONVERGENCE;
                    break;
                }

                /*
                Test for stopping criterion.
                The criterion is given by the following formula:
                |f(past_x) - f(x)| / max(1, |f(x)|) < \delta.
                */
                if (0 < param.past)
                {
                    /* We don't test the stopping criterion while k < past. */
                    if (param.past <= k)
                    {
                        /* The stopping criterion. */
                        rate = std::fabs(pf(k % param.past) - fx) / std::max(1.0, std::fabs(fx));

                        if (rate < param.delta)
                        {
                            ret = LBFGS_STOP;
                            break;
                        }
                    }

                    /* Store the current value of the cost function. */
                    pf(k % param.past) = fx;
                }

                if (param.max_iterations != 0 && param.max_iterations <= k)
                {
                    /* Maximum number of iterations. */
                    ret = LBFGSERR_MAXIMUMITERATION;
                    break;
                }

                /* Count the iteration number. */
                ++k;

                /*
                Fused update of s_{k+1} = x - xp, y_{k+1} = g - gp, d = -g,
                and inner products ys, yy, ss, ||gp||^2 in a single parallel pass.
                */
                double ss = 0.0, gpSqNorm = 0.0;
                detail::par_update_sy_and_d(
                    lm_s[static_cast<size_t>(end)].data(),
                    lm_y[static_cast<size_t>(end)].data(),
                    d.data(),
                    x.data(),
                    xp.data(),
                    g.data(),
                    gp.data(),
                    n,
                    nt,
                    ys,
                    yy,
                    ss,
                    gpSqNorm);
                lm_ys(end) = ys;

                cau = ss * std::sqrt(gpSqNorm) * param.cautious_factor;

                if (ys > cau)
                {
                    /*
                    Fused Nocedal two-loop recursion: algebraically identical to standard L-BFGS
                    while halving memory passes and thread barriers.
                    */
                    ++bound;
                    bound = m < bound ? m : bound;
                    end = (end + 1) % m;

                    j = (end + m - 1) % m;
                    double curDot = detail::par_dot(lm_s[static_cast<size_t>(j)].data(), d.data(), n, nt);
                    for (i = 0; i < bound; ++i)
                    {
                        lm_alpha(j) = curDot / lm_ys(j);
                        const double negAlpha = -lm_alpha(j);
                        if (i + 1 < bound)
                        {
                            const int jNext = (j + m - 1) % m;
                            curDot = detail::par_axpy_dot(
                                d.data(), negAlpha, lm_y[static_cast<size_t>(j)].data(),
                                lm_s[static_cast<size_t>(jNext)].data(), n, nt);
                            j = jNext;
                        }
                        else
                        {
                            curDot = detail::par_axpy_scale_dot(
                                d.data(), negAlpha, lm_y[static_cast<size_t>(j)].data(),
                                ys / yy, lm_y[static_cast<size_t>(j)].data(), n, nt);
                        }
                    }

                    for (i = 0; i < bound; ++i)
                    {
                        beta = curDot / lm_ys(j);
                        const double coeff = lm_alpha(j) - beta;
                        if (i + 1 < bound)
                        {
                            const int jNext = (j + 1) % m;
                            curDot = detail::par_axpy_dot(
                                d.data(), coeff, lm_s[static_cast<size_t>(j)].data(),
                                lm_y[static_cast<size_t>(jNext)].data(), n, nt);
                            j = jNext;
                        }
                        else
                        {
                            detail::par_axpy(d.data(), coeff, lm_s[static_cast<size_t>(j)].data(), n, nt);
                            j = (j + 1) % m;
                        }
                    }
                }

                /* The search direction d is ready. We try step = 1 first. */
                step = 1.0;
            }
        }

        /* Return the final value of the cost function. */
        f = fx;

        return ret;
    }

    /**
     * Get string description of an lbfgs_optimize() return code.
     *
     *  @param err          A value returned by lbfgs_optimize().
     */
    inline const char *lbfgs_strerror(const int err)
    {
        switch (err)
        {
        case LBFGS_CONVERGENCE:
            return "Success: reached convergence (g_epsilon).";

        case LBFGS_STOP:
            return "Success: met stopping criteria (past f decrease less than delta).";

        case LBFGS_CANCELED:
            return "The iteration has been canceled by the monitor callback.";

        case LBFGSERR_UNKNOWNERROR:
            return "Unknown error.";

        case LBFGSERR_INVALID_N:
            return "Invalid number of variables specified.";

        case LBFGSERR_INVALID_MEMSIZE:
            return "Invalid parameter lbfgs_parameter_t::mem_size specified.";

        case LBFGSERR_INVALID_GEPSILON:
            return "Invalid parameter lbfgs_parameter_t::g_epsilon specified.";

        case LBFGSERR_INVALID_TESTPERIOD:
            return "Invalid parameter lbfgs_parameter_t::past specified.";

        case LBFGSERR_INVALID_DELTA:
            return "Invalid parameter lbfgs_parameter_t::delta specified.";

        case LBFGSERR_INVALID_MINSTEP:
            return "Invalid parameter lbfgs_parameter_t::min_step specified.";

        case LBFGSERR_INVALID_MAXSTEP:
            return "Invalid parameter lbfgs_parameter_t::max_step specified.";

        case LBFGSERR_INVALID_FDECCOEFF:
            return "Invalid parameter lbfgs_parameter_t::f_dec_coeff specified.";

        case LBFGSERR_INVALID_SCURVCOEFF:
            return "Invalid parameter lbfgs_parameter_t::s_curv_coeff specified.";

        case LBFGSERR_INVALID_MACHINEPREC:
            return "Invalid parameter lbfgs_parameter_t::machine_prec specified.";

        case LBFGSERR_INVALID_MAXLINESEARCH:
            return "Invalid parameter lbfgs_parameter_t::max_linesearch specified.";

        case LBFGSERR_INVALID_FUNCVAL:
            return "The function value became NaN or Inf.";

        case LBFGSERR_MINIMUMSTEP:
            return "The line-search step became smaller than lbfgs_parameter_t::min_step.";

        case LBFGSERR_MAXIMUMSTEP:
            return "The line-search step became larger than lbfgs_parameter_t::max_step.";

        case LBFGSERR_MAXIMUMLINESEARCH:
            return "Line search reaches the maximum try number, assumptions not satisfied or precision not achievable.";

        case LBFGSERR_MAXIMUMITERATION:
            return "The algorithm routine reaches the maximum number of iterations.";

        case LBFGSERR_WIDTHTOOSMALL:
            return "Relative search interval width is at least lbfgs_parameter_t::machine_prec.";

        case LBFGSERR_INVALIDPARAMETERS:
            return "A logic error (negative line-search step) occurred.";

        case LBFGSERR_INCREASEGRADIENT:
            return "The current search direction increases the cost function value.";

        default:
            return "(unknown)";
        }
    }

} // namespace lbfgs

#endif