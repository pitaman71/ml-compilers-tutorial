// Runs lowered-call-example.mlir's @mm (C += A * B, 128x128x128) and checks it.
#include <math.h>
#include <stdio.h>
#include <stdint.h>
typedef struct { float *alloc, *data; int64_t offset, sizes[2], strides[2]; } M2;
void _mlir_ciface_mm(M2 *a, M2 *b, M2 *c);
enum { N = 128 };
static float A[N][N], B[N][N], C[N][N], R[N][N];
int main(void) {
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
    A[i][j] = (float)((i + 2 * j) % 7) - 3;
    B[i][j] = (float)((3 * i + j) % 5) - 2;
    C[i][j] = R[i][j] = (float)(i % 3);           // nonzero: checks accumulation into C
  }
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) for (int k = 0; k < N; k++) R[i][j] += A[i][k] * B[k][j];
  M2 a = {&A[0][0], &A[0][0], 0, {N, N}, {N, 1}}, b = {&B[0][0], &B[0][0], 0, {N, N}, {N, 1}},
     c = {&C[0][0], &C[0][0], 0, {N, N}, {N, 1}};
  _mlir_ciface_mm(&a, &b, &c);
  double err = 0;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) err = fmax(err, fabs(R[i][j] - C[i][j]));
  printf("max error %g\n", err);
  return err != 0;
}
