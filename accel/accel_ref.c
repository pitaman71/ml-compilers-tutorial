// Functional reference model of the accel coprocessor: one call per instruction.
// Executes immediately, so accel_wait has nothing to do; timing is not modelled.
#include <stdint.h>
#include <string.h>

enum { UNITS = 4, MREGS = 8, T = 64 };
static float mreg[UNITS][MREGS][T][T];

void accel_ld(int64_t unit, int64_t md, const float *base, int64_t stride_bytes) {
  for (int r = 0; r < T; r++)
    memcpy(mreg[unit][md][r], (const char *)base + r * stride_bytes, T * sizeof(float));
}

void accel_st(int64_t unit, int64_t ms, float *base, int64_t stride_bytes) {
  for (int r = 0; r < T; r++)
    memcpy((char *)base + r * stride_bytes, mreg[unit][ms][r], T * sizeof(float));
}

void accel_zero(int64_t unit, int64_t md) { memset(mreg[unit][md], 0, sizeof mreg[unit][md]); }

void accel_mma(int64_t unit, int64_t md, int64_t ma, int64_t mb) {
  for (int i = 0; i < T; i++)
    for (int k = 0; k < T; k++)
      for (int j = 0; j < T; j++)
        mreg[unit][md][i][j] += mreg[unit][ma][i][k] * mreg[unit][mb][k][j];
}

void accel_mov(int64_t unit, int64_t md, int64_t ms) { memcpy(mreg[unit][md], mreg[unit][ms], sizeof mreg[unit][md]); }

void accel_wait(int64_t unit) { (void)unit; }
