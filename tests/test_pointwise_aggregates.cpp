#define BOOST_TEST_MODULE TestPointwiseAggregates
#include <boost/test/unit_test.hpp>

#include <vector>
#include <tuple>

#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggr_emin.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>

#include "sample_problem.hpp"

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::backend::crs<double>     matrix;

// The scalar sample problem and block_size decoupled copies of it,
// numbered so that each point gets a diagonal block.
struct problem {
    int n;
    std::vector<ptrdiff_t> ptr, col, bptr, bcol;
    std::vector<double>    val, rhs, bval, brhs;

    problem(int m, int block_size) {
        n = sample_problem(m, val, col, ptr, rhs);

        bptr.push_back(0);
        for(int i = 0; i < n; ++i) {
            for(int k = 0; k < block_size; ++k) {
                for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                    bcol.push_back(col[j] * block_size + k);
                    bval.push_back(val[j]);
                }
                bptr.push_back(bcol.size());
                brhs.push_back(rhs[i]);
            }
        }
    }
};

template <template <class> class Coarsening>
size_t iterations(
        const std::vector<ptrdiff_t> &ptr,
        const std::vector<ptrdiff_t> &col,
        const std::vector<double> &val,
        const std::vector<double> &rhs,
        int block_size
        )
{
    typedef amgcl::make_solver<
        amgcl::amg<Backend, Coarsening, amgcl::relaxation::spai0>,
        amgcl::solver::cg<Backend>
        > Solver;

    typename Solver::params prm;
    prm.precond.coarsening.aggr.block_size = block_size;
    prm.precond.coarse_enough = 100 * block_size;

    ptrdiff_t n = rhs.size();
    Solver solve(std::tie(n, ptr, col, val), prm);

    std::vector<double> x(n, 0.0);
    return std::get<0>(solve(rhs, x));
}

BOOST_AUTO_TEST_SUITE( test_pointwise_aggregates )

BOOST_AUTO_TEST_CASE(test_pointwise_matrix)
{
    // Two by two blocks:
    //    4  0 |  0  0 |  5  0
    //    0  4 |  1 -2 |  0  0
    //   ------+-------+------
    //    0  0 |  4  0 |  0  0
    //    0  0 |  0  4 | -3  1
    //   ------+-------+------
    //    0  0 |  0  0 |  4  0
    //    0  0 |  0  0 |  0  4
    std::vector<ptrdiff_t> ptr = {0, 2, 5, 6, 9, 10, 11};
    std::vector<ptrdiff_t> col = {0, 4,   1, 2, 3,   2,   3, 4, 5,   4,   5};
    std::vector<double>    val = {4, 5,   4, 1, -2,  4,   4, -3, 1,  4,   4};

    auto A = amgcl::backend::pointwise_matrix(matrix(6, 6, ptr, col, val), 2);

    std::vector<ptrdiff_t> pptr = {0, 3, 5, 6};
    std::vector<ptrdiff_t> pcol = {0, 1, 2,   1, 2,   2};
    std::vector<double>    pval = {4, 2, 5,   4, 3,   4};

    BOOST_CHECK_EQUAL_COLLECTIONS(A->ptr, A->ptr + 4, pptr.begin(), pptr.end());
    BOOST_REQUIRE_EQUAL(A->nnz, pcol.size());
    BOOST_CHECK_EQUAL_COLLECTIONS(A->col, A->col + A->nnz, pcol.begin(), pcol.end());
    BOOST_CHECK_EQUAL_COLLECTIONS(A->val, A->val + A->nnz, pval.begin(), pval.end());
}

BOOST_AUTO_TEST_CASE(test_strong_connections)
{
    typedef amgcl::coarsening::pointwise_aggregates aggregates;

    for(int block_size = 2; block_size < 5; ++block_size) {
        problem p(8, block_size);
        aggregates::params prm;

        aggregates s(matrix(p.n, p.n, p.ptr, p.col, p.val), prm, 1);

        prm.block_size = block_size;
        aggregates b(matrix(p.n * block_size, p.n * block_size, p.bptr, p.bcol, p.bval), prm, 1);

        BOOST_CHECK_EQUAL(b.count, s.count * block_size);

        size_t wrong_id = 0, wrong_connection = 0;
        for(int i = 0, ib = 0; i < p.n; ++i) {
            for(int k = 0; k < block_size; ++k, ++ib) {
                if (b.id[ib] != s.id[i] * block_size + k) ++wrong_id;

                for(ptrdiff_t j = p.ptr[i], jb = p.bptr[ib]; j < p.ptr[i+1]; ++j, ++jb)
                    if (b.strong_connection[jb] != s.strong_connection[j]) ++wrong_connection;
            }
        }

        BOOST_CHECK_EQUAL(wrong_id, 0);
        BOOST_CHECK_EQUAL(wrong_connection, 0);
    }
}

BOOST_AUTO_TEST_CASE(test_block_convergence)
{
    problem p(16, 3);

    // The copies are decoupled, so the block problem is as hard as the scalar one.
    size_t s = iterations<amgcl::coarsening::smoothed_aggregation>(p.ptr, p.col, p.val, p.rhs, 1);
    size_t b = iterations<amgcl::coarsening::smoothed_aggregation>(p.bptr, p.bcol, p.bval, p.brhs, 3);
    BOOST_CHECK_LE(b, s + 1);

    s = iterations<amgcl::coarsening::smoothed_aggr_emin>(p.ptr, p.col, p.val, p.rhs, 1);
    b = iterations<amgcl::coarsening::smoothed_aggr_emin>(p.bptr, p.bcol, p.bval, p.brhs, 3);
    BOOST_CHECK_LE(b, s + 1);
}

BOOST_AUTO_TEST_SUITE_END()
