#ifndef AMGCL_NO_BOOST
#  define BOOST_TEST_MODULE TestSpmv
#  include <boost/test/unit_test.hpp>
#  define AMGCL_CHECK(cond) BOOST_CHECK(cond)
#else
#  include <cstdio>
#  include <cstdlib>
namespace {
int amgcl_test_failures = 0;
void amgcl_check_impl(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, line, expr);
        ++amgcl_test_failures;
    }
}
} // namespace
#  define AMGCL_CHECK(cond) amgcl_check_impl(static_cast<bool>(cond), #cond, __LINE__)
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "sample_problem.hpp"

namespace {

#if defined(AMGCL_TEST_REQUIRE_AVX2_FMA)
#  if !defined(__AVX2__) || !defined(__FMA__)
#    error "AMGCL_TEST_REQUIRE_AVX2_FMA requires AVX2 and FMA compiler flags"
#  endif
#  if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("no-avx,no-avx2,no-fma")))
bool host_supports_avx2_fma() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#  endif
#endif

template <typename V, typename C, typename P>
void check_crs_spmv_and_residual(double tol) {
    // 1. Empty matrix (0 rows, 0 nnz)
    {
        amgcl::backend::crs<V, C, P> empty_A;
        std::vector<V> x, y, rhs, res;
        amgcl::backend::spmv(static_cast<V>(1), empty_A, x, static_cast<V>(0), y);
        amgcl::backend::spmv(static_cast<V>(2), empty_A, x, static_cast<V>(3), y);
        amgcl::backend::residual(rhs, empty_A, x, res);
        AMGCL_CHECK(y.empty());
        AMGCL_CHECK(res.empty());
    }

    // 2. Matrix with empty rows and every row length from 0 to 33 inclusive
    const size_t nrows = 36; // lengths: 0, 0, 1, 2, ..., 33, 0
    const size_t ncols = 40;
    std::vector<P> ptr;
    std::vector<C> col;
    std::vector<V> val;
    ptr.push_back(0);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> dist(-3.5, 3.5);

    for (size_t r = 0; r < nrows; ++r) {
        size_t len = (r == 0 || r == nrows - 1) ? 0 : (r - 1);
        for (size_t k = 0; k < len; ++k) {
            col.push_back(static_cast<C>((r * 7 + k * 5) % ncols));
            val.push_back(static_cast<V>(dist(rng)));
        }
        ptr.push_back(static_cast<P>(col.size()));
    }

    amgcl::backend::crs<V, C, P> A(nrows, ncols, ptr, col, val);

    std::vector<V> x(ncols);
    for (size_t i = 0; i < ncols; ++i) x[i] = static_cast<V>(dist(rng));

    std::vector<V> y_init(nrows), rhs(nrows);
    for (size_t i = 0; i < nrows; ++i) {
        y_init[i] = static_cast<V>(dist(rng));
        rhs[i]    = static_cast<V>(dist(rng));
    }

    const double alphas[] = { 1.0, -1.0, 0.0, 2.375 };
    const double betas[]  = { 0.0, 1.0, -0.75 };

    for (size_t ia = 0; ia < sizeof(alphas) / sizeof(alphas[0]); ++ia) {
        for (size_t ib = 0; ib < sizeof(betas) / sizeof(betas[0]); ++ib) {
            const V alpha = static_cast<V>(alphas[ia]);
            const V beta  = static_cast<V>(betas[ib]);

            // Test std::vector
            std::vector<V> y_vec = y_init;
            if (betas[ib] == 0.0) {
                // Verify beta == 0 never reads y[i] (NaN-safe)
                std::fill(y_vec.begin(), y_vec.end(), std::numeric_limits<V>::quiet_NaN());
            }
            amgcl::backend::spmv(alpha, A, x, beta, y_vec);

            // Test numa_vector
            amgcl::backend::numa_vector<V> x_numa(x);
            amgcl::backend::numa_vector<V> y_numa(y_init);
            if (betas[ib] == 0.0) {
                for (size_t i = 0; i < nrows; ++i) {
                    y_numa[i] = std::numeric_limits<V>::quiet_NaN();
                }
            }
            amgcl::backend::spmv(alpha, A, x_numa, beta, y_numa);

            // Test iterator_range
            std::vector<V> y_rng_buf = y_init;
            if (betas[ib] == 0.0) {
                std::fill(y_rng_buf.begin(), y_rng_buf.end(), std::numeric_limits<V>::quiet_NaN());
            }
            auto x_rng = amgcl::make_iterator_range(x.data(), x.data() + x.size());
            auto y_rng = amgcl::make_iterator_range(y_rng_buf.data(), y_rng_buf.data() + y_rng_buf.size());
            amgcl::backend::spmv(alpha, A, x_rng, beta, y_rng);

            for (size_t r = 0; r < nrows; ++r) {
                long double dot = 0.0L;
                for (P j = ptr[r]; j < ptr[r + 1]; ++j) {
                    dot += static_cast<long double>(val[j]) * static_cast<long double>(x[col[j]]);
                }
                long double ref = static_cast<long double>(alpha) * dot;
                if (betas[ib] != 0.0) {
                    ref += static_cast<long double>(beta) * static_cast<long double>(y_init[r]);
                }

                const double scale = std::max(1.0, std::fabs(static_cast<double>(ref)));
                AMGCL_CHECK(std::isfinite(y_vec[r]));
                AMGCL_CHECK(std::isfinite(y_numa[r]));
                AMGCL_CHECK(std::isfinite(y_rng_buf[r]));
                AMGCL_CHECK(std::fabs(static_cast<double>(y_vec[r]) - static_cast<double>(ref)) <= tol * scale);
                AMGCL_CHECK(std::fabs(static_cast<double>(y_numa[r]) - static_cast<double>(ref)) <= tol * scale);
                AMGCL_CHECK(std::fabs(static_cast<double>(y_rng_buf[r]) - static_cast<double>(ref)) <= tol * scale);
            }
        }
    }

    // 3. Residual check (distinct rhs/res and in-place rhs == res)
    std::vector<V> res(nrows, std::numeric_limits<V>::quiet_NaN());
    amgcl::backend::residual(rhs, A, x, res);

    std::vector<V> res_inplace = rhs;
    amgcl::backend::residual(res_inplace, A, x, res_inplace);

    for (size_t r = 0; r < nrows; ++r) {
        long double dot = 0.0L;
        for (P j = ptr[r]; j < ptr[r + 1]; ++j) {
            dot += static_cast<long double>(val[j]) * static_cast<long double>(x[col[j]]);
        }
        long double ref = static_cast<long double>(rhs[r]) - dot;
        const double scale = std::max(1.0, std::fabs(static_cast<double>(ref)));
        AMGCL_CHECK(std::isfinite(res[r]));
        AMGCL_CHECK(std::fabs(static_cast<double>(res[r]) - static_cast<double>(ref)) <= tol * scale);
        AMGCL_CHECK(res[r] == res_inplace[r]);
    }
}

void check_non_scalar_and_adapter_fallback() {
    // Complex values (generic row_iterator fallback)
    {
        typedef std::complex<double> Cpx;
        std::vector<ptrdiff_t> ptr = { 0, 2, 4 };
        std::vector<ptrdiff_t> col = { 0, 1, 0, 1 };
        std::vector<Cpx> val = { Cpx(1.0, 2.0), Cpx(-1.0, 0.5), Cpx(0.5, -1.0), Cpx(2.0, 1.0) };
        amgcl::backend::crs<Cpx> A(2, 2, ptr, col, val);
        std::vector<Cpx> x = { Cpx(2.0, -1.0), Cpx(0.0, 3.0) };
        std::vector<Cpx> y(2, Cpx(0.0, 0.0));
        amgcl::backend::spmv(Cpx(1.0, 0.0), A, x, Cpx(0.0, 0.0), y);
        Cpx r0 = val[0] * x[0] + val[1] * x[1];
        Cpx r1 = val[2] * x[0] + val[3] * x[1];
        AMGCL_CHECK(std::abs(y[0] - r0) < 1e-12);
        AMGCL_CHECK(std::abs(y[1] - r1) < 1e-12);
    }

    // Static matrix block values (generic row_iterator fallback)
    {
        typedef amgcl::static_matrix<double, 2, 2> Mat2;
        typedef amgcl::static_matrix<double, 2, 1> Vec2;
        std::vector<ptrdiff_t> ptr = { 0, 1 };
        std::vector<ptrdiff_t> col = { 0 };
        Mat2 m = amgcl::math::zero<Mat2>();
        m(0, 0) = 2.0; m(0, 1) = 1.0; m(1, 0) = -1.0; m(1, 1) = 3.0;
        std::vector<Mat2> val = { m };
        amgcl::backend::crs<Mat2> A(1, 1, ptr, col, val);
        amgcl::backend::numa_vector<Vec2> x(1), y(1);
        x[0](0) = 4.0; x[0](1) = -2.0;
        amgcl::backend::spmv(1.0, A, x, 0.0, y);
        AMGCL_CHECK(std::fabs(y[0](0) - 6.0) < 1e-12);
        AMGCL_CHECK(std::fabs(y[0](1) - (-10.0)) < 1e-12);
    }

    // Tuple CRS adapter (generic row_iterator fallback)
    {
        size_t n = 2;
        std::vector<int> ptr = { 0, 2, 3 };
        std::vector<int> col = { 0, 1, 1 };
        std::vector<double> val = { 3.0, -1.0, 5.0 };
        std::vector<double> x = { 2.0, 4.0 };
        std::vector<double> y(2, 1.0);
        amgcl::backend::spmv(1.0, std::tie(n, ptr, col, val), x, 2.0, y);
        AMGCL_CHECK(std::fabs(y[0] - 4.0) < 1e-12);
        AMGCL_CHECK(std::fabs(y[1] - 22.0) < 1e-12);
    }
}

template <typename V>
void check_poisson_amg_solve(double tol) {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val, rhs;
    int n = sample_problem(16, val, col, ptr, rhs);

    typedef amgcl::backend::builtin<V> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<
            Backend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::spai0
        >,
        amgcl::solver::cg<Backend>
    > CgSolver;

    typedef amgcl::make_solver<
        amgcl::amg<
            Backend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::spai0
        >,
        amgcl::solver::bicgstab<Backend>
    > BicgSolver;

    typename CgSolver::params cg_prm;
    cg_prm.solver.tol = static_cast<V>(tol);
    CgSolver cg_solve(std::tie(n, ptr, col, val), cg_prm);
    std::vector<V> x_cg(n, static_cast<V>(0));
    size_t iters_cg = 0;
    double err_cg = 1.0;
    std::tie(iters_cg, err_cg) = cg_solve(rhs, x_cg);
    AMGCL_CHECK(iters_cg > 0);
    AMGCL_CHECK(err_cg < tol * 10.0);

    typename BicgSolver::params bi_prm;
    bi_prm.solver.tol = static_cast<V>(tol);
    BicgSolver bi_solve(std::tie(n, ptr, col, val), bi_prm);
    std::vector<V> x_bi(n, static_cast<V>(0));
    size_t iters_bi = 0;
    double err_bi = 1.0;
    std::tie(iters_bi, err_bi) = bi_solve(rhs, x_bi);
    AMGCL_CHECK(iters_bi > 0);
    AMGCL_CHECK(err_bi < tol * 10.0);
}

void run_all_spmv_tests() {
#if defined(AMGCL_TEST_REQUIRE_AVX2_FMA) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (!host_supports_avx2_fma()) {
        return;
    }
#endif
    check_crs_spmv_and_residual<double, ptrdiff_t, ptrdiff_t>(1e-12);
    check_crs_spmv_and_residual<double, int,       ptrdiff_t>(1e-12);
    check_crs_spmv_and_residual<double, int,       int      >(1e-12);
    check_crs_spmv_and_residual<double, uint32_t,  size_t   >(1e-12);
    check_crs_spmv_and_residual<float,  ptrdiff_t, ptrdiff_t>(1e-5);
    check_crs_spmv_and_residual<float,  int,       int      >(1e-5);
    check_crs_spmv_and_residual<float,  uint32_t,  size_t   >(1e-5);
    check_non_scalar_and_adapter_fallback();
    check_poisson_amg_solve<double>(1e-8);
    check_poisson_amg_solve<float>(1e-4);
}

} // namespace

#ifndef AMGCL_NO_BOOST
BOOST_AUTO_TEST_CASE(crs_spmv_and_residual)
{
    run_all_spmv_tests();
}
#else
int main() {
    run_all_spmv_tests();
    if (amgcl_test_failures != 0) {
        std::fprintf(stderr, "FAILED with %d check failure(s)\n", amgcl_test_failures);
        return 1;
    }
    std::printf("PASS: all AMGCL CRS SpMV, residual, fallback, and Poisson AMG solver tests passed.\n");
    return 0;
}
#endif
