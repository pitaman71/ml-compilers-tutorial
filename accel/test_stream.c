// The instruction stream part 14 expects for C = A * B (256x256x512) on 4 units:
// each unit owns a 128x128 quarter of C = two blocks of 1x2 tiles; K = 8 tiles of 64.
// Registers per block: m0, m1 accumulators; A in m2/m3; B (column j) in m4/m5; B (column j+1) in m6/m7.
#include <math.h>
#include <stdio.h>
#include <stdint.h>
void accel_ld(int64_t, int64_t, const float *, int64_t);
void accel_st(int64_t, int64_t, float *, int64_t);
void accel_zero(int64_t, int64_t);
void accel_mma(int64_t, int64_t, int64_t, int64_t);
void accel_wait(int64_t);

enum { M = 256, N = 256, K = 512, U = 4, NK = K / 64 };
static float A[M][K], B[K][N], C[M][N];
#define SA (K * sizeof(float))     /* row strides in bytes */
#define SB (N * sizeof(float))
#define SC (N * sizeof(float))

int main(void) {
  for (int i = 0; i < M; i++) for (int k = 0; k < K; k++) A[i][k] = (float)((i + 2 * k) % 7) - 3;
  for (int k = 0; k < K; k++) for (int j = 0; j < N; j++) B[k][j] = (float)((3 * k + j) % 5) - 2;

  for (int blk = 0; blk < 2; blk++) {                 // wave: block blk on every unit
    int i0[U], j0[U];
    for (int u = 0; u < U; u++) {                     // unit u owns quarter (u/2, u%2)
      i0[u] = (u / 2) * 128 + blk * 64;
      j0[u] = (u % 2) * 128;
    }
    for (int u = 0; u < U; u++) {                     // prologue: accumulators, first tiles
      accel_zero(u, 0); accel_zero(u, 1);
      accel_ld(u, 2, &A[i0[u]][0], SA);
      accel_ld(u, 4, &B[0][j0[u]], SB);
      accel_ld(u, 6, &B[0][j0[u] + 64], SB);
    }
    for (int k = 0; k < NK; k += 2) {                 // pipelined K loop, unrolled by 2
      for (int u = 0; u < U; u++) {                   // units interleaved
        int a = (k + 1) * 64;
        accel_ld(u, 3, &A[i0[u]][a], SA);             // stage 0 of k+1 ...
        accel_ld(u, 5, &B[a][j0[u]], SB);
        accel_ld(u, 7, &B[a][j0[u] + 64], SB);
        accel_mma(u, 0, 2, 4);                        // ... overlaps stage 1 of k
        accel_mma(u, 1, 2, 6);
        if (k + 2 < NK) {
          int b = (k + 2) * 64;
          accel_ld(u, 2, &A[i0[u]][b], SA);           // stage 0 of k+2 ...
          accel_ld(u, 4, &B[b][j0[u]], SB);
          accel_ld(u, 6, &B[b][j0[u] + 64], SB);
        }
        accel_mma(u, 0, 3, 5);                        // ... overlaps stage 1 of k+1
        accel_mma(u, 1, 3, 7);
      }
    }
    for (int u = 0; u < U; u++) {
      accel_st(u, 0, &C[i0[u]][j0[u]], SC);
      accel_st(u, 1, &C[i0[u]][j0[u] + 64], SC);
    }
  }
  for (int u = 0; u < U; u++) accel_wait(u);

  double err = 0;
  for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
    float ref = 0;
    for (int k = 0; k < K; k++) ref += A[i][k] * B[k][j];
    err = fmax(err, fabs(ref - C[i][j]));
  }
  printf("max error %g\n", err);
  return err != 0;
}
