// C = A * B for 128x128x256 on 4 units: each unit owns one 64x64 tile of C.
#include <math.h>
#include <stdio.h>
#include <stdint.h>
void accel_ld(int64_t, int64_t, const float *, int64_t);
void accel_st(int64_t, int64_t, float *, int64_t);
void accel_zero(int64_t, int64_t);
void accel_mma(int64_t, int64_t, int64_t, int64_t);
void accel_wait(int64_t);

enum { M = 128, N = 128, K = 256 };
static float A[M][K], B[K][N], C[M][N];

int main(void) {
  for (int i = 0; i < M; i++) for (int k = 0; k < K; k++) A[i][k] = (float)((i + 2 * k) % 7) - 3;
  for (int k = 0; k < K; k++) for (int j = 0; j < N; j++) B[k][j] = (float)((3 * k + j) % 5) - 2;
  for (int u = 0; u < 4; u++) {
    int i0 = (u / 2) * 64, j0 = (u % 2) * 64;
    accel_zero(u, 0);                                   // m0: accumulator
    for (int k0 = 0; k0 < K; k0 += 64) {
      int buf = (k0 / 64) % 2;                           // alternate m2/m3 and m4/m5
      accel_ld(u, 2 + buf, &A[i0][k0], K * sizeof(float));
      accel_ld(u, 4 + buf, &B[k0][j0], N * sizeof(float));
      accel_mma(u, 0, 2 + buf, 4 + buf);
    }
    accel_st(u, 0, &C[i0][j0], N * sizeof(float));
  }
  for (int u = 0; u < 4; u++) accel_wait(u);
  double err = 0;
  for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
    float ref = 0;
    for (int k = 0; k < K; k++) ref += A[i][k] * B[k][j];
    err = fmax(err, fabs(ref - C[i][j]));
  }
  printf("max error %g\n", err);
  return err != 0;
}
