const EARTH_ESCAPE_VELOCITY_KMS = 11.186;

export function computeMutualEscapeVelocity(mTar: number, mImp: number): number {
  const safeTar = Math.max(0.001, mTar);
  const safeImp = Math.max(0.001, mImp);
  return (
    EARTH_ESCAPE_VELOCITY_KMS *
    Math.sqrt(
      (safeTar + safeImp) / (Math.cbrt(safeTar) + Math.cbrt(safeImp))
    )
  );
}

export function computeNormalizedVelocity(
  mTar: number,
  mImp: number,
  velocityKms: number
): number {
  const vEsc = computeMutualEscapeVelocity(mTar, mImp);
  return velocityKms / vEsc;
}
