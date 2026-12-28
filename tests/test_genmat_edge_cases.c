/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Regression tests for genmat_generate_csr() edge cases:
 *   - 1x1 non-symmetric and symmetric matrices (max == 0, odd size)
 *   - square matrices where imbalance clamping produces max == 0
 *   - odd-sized symmetric matrices (middle row must be row n/2, valid CSR)
 *   - zero-density symmetric matrices with min == 0
 *
 * Run under ASan/UBSan to catch zero-length allocations and out-of-bounds
 * writes in the square distribute_* functions.
 */

#include <stdio.h>
#include <stdlib.h>

#include "genmat.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what)
{
    checks++;
    printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond)
    {
        failures++;
    }
}

static int is_canonical_csr(const csr_matrix_t *m)
{
    if (m->nrows <= 0 || m->ncols <= 0 || m->nnz < 0)
    {
        return 0;
    }
    if (!m->row_ptr || m->row_ptr[0] != 0 || m->row_ptr[m->nrows] != m->nnz)
    {
        return 0;
    }
    for (int i = 0; i < m->nrows; i++)
    {
        int start = m->row_ptr[i];
        int end = m->row_ptr[i + 1];
        if (end < start)
        {
            return 0;
        }
        int prev = -1;
        for (int p = start; p < end; p++)
        {
            int col = m->col_idx[p];
            if (col < 0 || col >= m->ncols || col <= prev)
            {
                return 0;
            }
            prev = col;
        }
    }
    return 1;
}

static void check_case(const char *label, genmat_params_t p)
{
    csr_matrix_t m = genmat_generate_csr(p);
    check(m.nrows == p.row_cnt && m.ncols == p.col_cnt, label);
    check(is_canonical_csr(&m), "output is canonical CSR");
    genmat_free_csr(&m);
}

int main(void)
{
    printf("genmat edge cases\n");

    /* 1x1 non-symmetric with density 0.0 and 1.0 (max == 0) */
    {
        genmat_params_t p = genmat_default_params(1, 1);
        p.density = 0.0;
        p.random_seed = 1;
        check_case("1x1 nonsym density=0.0", p);
    }
    {
        genmat_params_t p = genmat_default_params(1, 1);
        p.density = 1.0;
        p.random_seed = 1;
        check_case("1x1 nonsym density=1.0", p);
    }

    /* 100x100 non-symmetric where imbalance=0 clamps max to 0 (case 1) */
    {
        genmat_params_t p = genmat_default_params(100, 100);
        p.density = 0.001;
        p.imbalance = 0.0;
        p.random_seed = 1;
        check_case("100x100 nonsym imbalance=0.0 density=0.001", p);
    }

    /* 100x100 non-symmetric with small low_bandwidth (case 2) and max == 0 */
    {
        genmat_params_t p = genmat_default_params(100, 100);
        p.density = 0.001;
        p.imbalance = 0.0;
        p.low_bandwidth = 10;
        p.up_bandwidth = 10;
        p.random_seed = 1;
        check_case("100x100 nonsym banded imbalance=0.0 density=0.001", p);
    }

    /* 1x1 symmetric (is_r_odd off-by-one + max == 0) */
    {
        genmat_params_t p = genmat_default_params(1, 1);
        p.is_symmetric = 1;
        p.density = 1.0;
        p.random_seed = 1;
        check_case("1x1 sym density=1.0", p);
    }

    /* 3x3 symmetric (odd size: middle row must be row 1, not overwrite row 0) */
    {
        genmat_params_t p = genmat_default_params(3, 3);
        p.is_symmetric = 1;
        p.density = 0.5;
        p.random_seed = 1;
        check_case("3x3 sym density=0.5", p);
    }

    /* 11x11 symmetric with density=0.0 and min=0 (curr_degree == 0) */
    {
        genmat_params_t p = genmat_default_params(11, 11);
        p.is_symmetric = 1;
        p.density = 0.0;
        p.min = 0;
        p.random_seed = 1;
        check_case("11x11 sym density=0.0 min=0", p);
    }

    /* 11x11 symmetric banded (case 1: low_bandwidth < row_cnt / 2) */
    {
        genmat_params_t p = genmat_default_params(11, 11);
        p.is_symmetric = 1;
        p.density = 0.0;
        p.min = 0;
        p.low_bandwidth = 2;
        p.random_seed = 1;
        check_case("11x11 sym banded density=0.0 min=0", p);
    }

    printf("\ntest_genmat_edge_cases: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
