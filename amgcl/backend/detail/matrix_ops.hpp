#ifndef AMGCL_BACKEND_DETAIL_MATRIX_OPS_HPP
#define AMGCL_BACKEND_DETAIL_MATRIX_OPS_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file    amgcl/adapter/detail/matrix_ops.hpp
 * \author  Denis Demidov <dennis.demidov@gmail.com>
 * \brief   Sparse matrix operations for matrices that provide row_iterator.
 */

#include <type_traits>
#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#endif
#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace backend {

template <typename val_t, typename col_t, typename ptr_t>
struct crs;

namespace detail {

template <class Matrix, class Enable = void>
struct use_builtin_matrix_ops : std::false_type {};

template <class Matrix>
struct is_scalar_crs : std::false_type {};

template <typename V, typename C, typename P>
struct is_scalar_crs< amgcl::backend::crs<V, C, P> >
    : std::is_arithmetic<V> {};

template <class Matrix, class Vector1, class Vector2>
struct use_fast_crs_spmv
    : std::integral_constant<bool,
        is_scalar_crs<Matrix>::value &&
        std::is_same<typename value_type<Matrix>::type, typename value_type<Vector1>::type>::value &&
        std::is_same<typename value_type<Matrix>::type, typename value_type<Vector2>::type>::value
    > {};

template <class Matrix, class Vector1, class Vector2, class Vector3>
struct use_fast_crs_residual
    : std::integral_constant<bool,
        is_scalar_crs<Matrix>::value &&
        std::is_same<typename value_type<Matrix>::type, typename value_type<Vector1>::type>::value &&
        std::is_same<typename value_type<Matrix>::type, typename value_type<Vector2>::type>::value &&
        std::is_same<typename value_type<Matrix>::type, typename value_type<Vector3>::type>::value
    > {};

template <typename V>
struct crs_row_dot_impl {
    template <typename C, typename P, class Vector>
    static inline V apply(
            const C *col, const V *val, const Vector &x, P row_beg, P row_end
            )
    {
        V s0 = math::zero<V>();
        V s1 = math::zero<V>();
        V s2 = math::zero<V>();
        V s3 = math::zero<V>();

        P j = row_beg;
        const P row_end4 = row_beg + ((row_end - row_beg) & ~static_cast<P>(3));
        for (; j < row_end4; j += 4) {
            s0 += val[j    ] * x[col[j    ]];
            s1 += val[j + 1] * x[col[j + 1]];
            s2 += val[j + 2] * x[col[j + 2]];
            s3 += val[j + 3] * x[col[j + 3]];
        }

        if (row_end - j >= 2) {
            s0 += val[j    ] * x[col[j    ]];
            s1 += val[j + 1] * x[col[j + 1]];
            j += 2;
        }
        if (j < row_end) {
            s2 += val[j] * x[col[j]];
        }
        return (s0 + s1) + (s2 + s3);
    }
};

#if defined(__AVX2__) && defined(__FMA__)
template <>
struct crs_row_dot_impl<double> {
    template <typename C, typename P, class Vector>
    static inline double apply(
            const C *col, const double *val, const Vector &x, P row_beg, P row_end
            )
    {
        __m256d acc = _mm256_setzero_pd();
        P j = row_beg;
        const P row_end4 = row_beg + ((row_end - row_beg) & ~static_cast<P>(3));
        for (; j < row_end4; j += 4) {
            __m256d va  = _mm256_loadu_pd(val + j);
            // Build vx from two 128-bit halves to avoid slow hardware vgatherqpd.
            __m128d x01 = _mm_set_pd(x[col[j + 1]], x[col[j    ]]);
            __m128d x23 = _mm_set_pd(x[col[j + 3]], x[col[j + 2]]);
            __m256d vx  = _mm256_insertf128_pd(_mm256_castpd128_pd256(x01), x23, 1);
            acc = _mm256_fmadd_pd(va, vx, acc);
        }

        __m128d lo = _mm256_castpd256_pd128(acc);
        __m128d hi = _mm256_extractf128_pd(acc, 1);

        if (row_end - j >= 2) {
            __m128d va = _mm_loadu_pd(val + j);
            __m128d vx = _mm_set_pd(x[col[j + 1]], x[col[j]]);
            lo = _mm_fmadd_pd(va, vx, lo);
            j += 2;
        }

        __m128d s01 = _mm_add_pd(lo, hi);
        double sum  = _mm_cvtsd_f64(_mm_add_sd(s01, _mm_unpackhi_pd(s01, s01)));

        if (j < row_end) {
            sum += val[j] * x[col[j]];
        }
        return sum;
    }
};

template <>
struct crs_row_dot_impl<float> {
    template <typename C, typename P, class Vector>
    static inline float apply(
            const C *col, const float *val, const Vector &x, P row_beg, P row_end
            )
    {
        __m256 acc8 = _mm256_setzero_ps();
        P j = row_beg;
        const P row_end8 = row_beg + ((row_end - row_beg) & ~static_cast<P>(7));
        for (; j < row_end8; j += 8) {
            __m256 va  = _mm256_loadu_ps(val + j);
            __m128 x03 = _mm_set_ps(
                    x[col[j + 3]], x[col[j + 2]], x[col[j + 1]], x[col[j]]
                    );
            __m128 x47 = _mm_set_ps(
                    x[col[j + 7]], x[col[j + 6]], x[col[j + 5]], x[col[j + 4]]
                    );
            __m256 vx  = _mm256_insertf128_ps(_mm256_castps128_ps256(x03), x47, 1);
            acc8 = _mm256_fmadd_ps(va, vx, acc8);
        }

        __m128 lo   = _mm256_castps256_ps128(acc8);
        __m128 hi   = _mm256_extractf128_ps(acc8, 1);
        __m128 acc4 = _mm_add_ps(lo, hi);

        if (row_end - j >= 4) {
            __m128 va = _mm_loadu_ps(val + j);
            __m128 vx = _mm_set_ps(
                    x[col[j + 3]], x[col[j + 2]], x[col[j + 1]], x[col[j]]
                    );
            acc4 = _mm_fmadd_ps(va, vx, acc4);
            j += 4;
        }

        __m128 shuf = _mm_movehdup_ps(acc4);
        __m128 sums = _mm_add_ps(acc4, shuf);
        shuf        = _mm_movehl_ps(shuf, sums);
        float sum   = _mm_cvtss_f32(_mm_add_ss(sums, shuf));

        for (; j < row_end; ++j) {
            sum += val[j] * x[col[j]];
        }
        return sum;
    }
};
#endif

template <class Alpha, class Matrix, class Vector1, class Beta, class Vector2>
void apply_spmv_dispatch(
        Alpha alpha, const Matrix &A, const Vector1 &x, Beta beta, Vector2 &y,
        std::false_type
        )
{
    typedef typename value_type<Vector2>::type V;

    const ptrdiff_t n = static_cast<ptrdiff_t>( rows(A) );

    if (!math::is_zero(beta)) {
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            V sum = math::zero<V>();
            for(typename row_iterator<Matrix>::type a = row_begin(A, i); a; ++a)
                sum += a.value() * x[ a.col() ];
            y[i] = alpha * sum + beta * y[i];
        }
    } else {
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            V sum = math::zero<V>();
            for(typename row_iterator<Matrix>::type a = row_begin(A, i); a; ++a)
                sum += a.value() * x[ a.col() ];
            y[i] = alpha * sum;
        }
    }
}

template <class Alpha, typename V, typename C, typename P, class Vector1, class Beta, class Vector2>
void apply_spmv_dispatch(
        Alpha alpha, const crs<V, C, P> &A, const Vector1 &x, Beta beta, Vector2 &y,
        std::true_type
        )
{
    const ptrdiff_t n = static_cast<ptrdiff_t>( A.nrows );
    const P * const ptr = A.ptr;
    const C * const col = A.col;
    const V * const val = A.val;

    if (!math::is_zero(beta)) {
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            V sum = crs_row_dot_impl<V>::apply(col, val, x, ptr[i], ptr[i + 1]);
            y[i] = alpha * sum + beta * y[i];
        }
    } else {
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            V sum = crs_row_dot_impl<V>::apply(col, val, x, ptr[i], ptr[i + 1]);
            y[i] = alpha * sum;
        }
    }
}

template <class Matrix, class Vector1, class Vector2, class Vector3>
void apply_residual_dispatch(
        Vector1 const &rhs,
        Matrix  const &A,
        Vector2 const &x,
        Vector3       &res,
        std::false_type
        )
{
    typedef typename value_type<Vector3>::type V;

    const ptrdiff_t n = static_cast<ptrdiff_t>( rows(A) );

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        V sum = math::zero<V>();
        for(typename row_iterator<Matrix>::type a = row_begin(A, i); a; ++a)
            sum += a.value() * x[ a.col() ];
        res[i] = rhs[i] - sum;
    }
}

template <typename V, typename C, typename P, class Vector1, class Vector2, class Vector3>
void apply_residual_dispatch(
        Vector1         const &rhs,
        crs<V, C, P>    const &A,
        Vector2         const &x,
        Vector3               &res,
        std::true_type
        )
{
    const ptrdiff_t n = static_cast<ptrdiff_t>( A.nrows );
    const P * const ptr = A.ptr;
    const C * const col = A.col;
    const V * const val = A.val;

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        V sum = crs_row_dot_impl<V>::apply(col, val, x, ptr[i], ptr[i + 1]);
        res[i] = rhs[i] - sum;
    }
}

} // namespace detail

template <class Alpha, class Matrix, class Vector1, class Beta, class Vector2>
struct spmv_impl<
    Alpha, Matrix, Vector1, Beta, Vector2,
    typename std::enable_if<
        detail::use_builtin_matrix_ops<Matrix>::value &&
        math::static_rows<typename value_type<Matrix>::type>::value == math::static_rows<typename value_type<Vector1>::type>::value &&
        math::static_rows<typename value_type<Matrix>::type>::value == math::static_rows<typename value_type<Vector2>::type>::value
        >::type
    >
{
    static void apply(
            Alpha alpha, const Matrix &A, const Vector1 &x, Beta beta, Vector2 &y
            )
    {
        detail::apply_spmv_dispatch(
                alpha, A, x, beta, y,
                detail::use_fast_crs_spmv<Matrix, Vector1, Vector2>()
                );
    }
};

template <class Matrix, class Vector1, class Vector2, class Vector3>
struct residual_impl<
    Matrix, Vector1, Vector2, Vector3,
    typename std::enable_if<
        detail::use_builtin_matrix_ops<Matrix>::value &&
        math::static_rows<typename value_type<Matrix>::type>::value == math::static_rows<typename value_type<Vector1>::type>::value &&
        math::static_rows<typename value_type<Matrix>::type>::value == math::static_rows<typename value_type<Vector2>::type>::value &&
        math::static_rows<typename value_type<Matrix>::type>::value == math::static_rows<typename value_type<Vector3>::type>::value
        >::type
    >
{
    static void apply(
            Vector1 const &rhs,
            Matrix  const &A,
            Vector2 const &x,
            Vector3       &res
            )
    {
        detail::apply_residual_dispatch(
                rhs, A, x, res,
                detail::use_fast_crs_residual<Matrix, Vector1, Vector2, Vector3>()
                );
    }
};

/* Allows to do matrix-vector products with mixed scalar/nonscalar types.
 * Reinterprets pointers to the vectors data into appropriate types.
 */
template <class Alpha, class Matrix, class Vector1, class Beta, class Vector2>
struct spmv_impl<
    Alpha, Matrix, Vector1, Beta, Vector2,
    typename std::enable_if<
            detail::use_builtin_matrix_ops<Matrix>::value && (
            math::static_rows<typename value_type<Matrix>::type>::value != math::static_rows<typename value_type<Vector1>::type>::value ||
            math::static_rows<typename value_type<Matrix>::type>::value != math::static_rows<typename value_type<Vector2>::type>::value)
        >::type
    >
{
    static void apply(
            Alpha alpha, const Matrix &A, const Vector1 &x, Beta beta, Vector2 &y
            )
    {
        typedef typename value_type<Matrix>::type V;

        auto X = backend::reinterpret_as_rhs<V>(x);
        auto Y = backend::reinterpret_as_rhs<V>(y);

        spmv(alpha, A, X, beta, Y);
    }
};

template <class Matrix, class Vector1, class Vector2, class Vector3>
struct residual_impl<
    Matrix, Vector1, Vector2, Vector3,
    typename std::enable_if<
            detail::use_builtin_matrix_ops<Matrix>::value && (
            math::static_rows<typename value_type<Matrix>::type>::value != math::static_rows<typename value_type<Vector1>::type>::value ||
            math::static_rows<typename value_type<Matrix>::type>::value != math::static_rows<typename value_type<Vector2>::type>::value ||
            math::static_rows<typename value_type<Matrix>::type>::value != math::static_rows<typename value_type<Vector3>::type>::value)
        >::type
    >
{
    static void apply(
            Vector1 const &f,
            Matrix  const &A,
            Vector2 const &x,
            Vector3       &r
            )
    {
        typedef typename value_type<Matrix>::type V;

        auto X = backend::reinterpret_as_rhs<V>(x);
        auto F = backend::reinterpret_as_rhs<V>(f);
        auto R = backend::reinterpret_as_rhs<V>(r);

        residual(F, A, X, R);
    }
};

} // namespace backend
} // namespace amgcl

#endif
