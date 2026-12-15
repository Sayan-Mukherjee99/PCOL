const EARTH_ESCAPE_VELOCITY_KMS = 11.186;
const G_SI = 6.6743e-11;
const M_EARTH_KG = 5.9722e24;
const R_EARTH_M = 6.371e6;
const BULK_DENSITY_SI = 5514.0;
const LS_C_STAR = 1.9;
const LS_MU_BAR = 0.37;

export function computeMutualEscapeVelocity(mTar: number, mImp: number): number {
  const safeTar = Math.max(0.0001, mTar);
  const safeImp = Math.max(0.0001, mImp);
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

/** Exact Leinhardt & Stewart (2012) dimensionless disruption energy ratio Q_R / Q*_RD. */
export function computeDisruptionEnergyRatio(
  mTarEarth: number,
  mImpEarth: number,
  velocityKms: number,
  impactAngleDeg: number
): number {
  const m1 = Math.max(1e-6, mTarEarth) * M_EARTH_KG;
  const m2 = Math.max(1e-6, mImpEarth) * M_EARTH_KG;
  const mTot = m1 + m2;
  const gamma = mImpEarth / Math.max(1e-6, mTarEarth);
  const b = Math.sin((Math.max(0, Math.min(90, impactAngleDeg)) * Math.PI) / 180);

  const mu = (m1 * m2) / mTot;
  const vMs = Math.max(0, velocityKms) * 1000;
  const qR = (0.5 * mu * vMs * vMs) / mTot;

  const rC1 = Math.cbrt((3 * mTot) / (4 * Math.PI * BULK_DENSITY_SI));
  const r1 = R_EARTH_M * Math.cbrt(Math.max(1e-6, mTarEarth));
  const r2 = R_EARTH_M * Math.cbrt(Math.max(1e-6, mImpEarth));

  const qRdEq1 = LS_C_STAR * (4 / 5) * Math.PI * BULK_DENSITY_SI * G_SI * rC1 * rC1;
  const gammaFactor = Math.pow(
    Math.pow(1 + gamma, 2) / Math.max(1e-6, 4 * gamma),
    2 / (3 * LS_MU_BAR) - 1
  );
  const qRd0 = qRdEq1 * gammaFactor;

  const lOverlap = (r1 + r2) * (1 - b);
  let alpha = 1.0;
  if (lOverlap <= 0) {
    alpha = 0.02;
  } else if (lOverlap < 2 * r2) {
    alpha = Math.max(
      0.02,
      Math.min(
        1.0,
        (3 * r2 * lOverlap * lOverlap - lOverlap * lOverlap * lOverlap) /
          (4 * r2 * r2 * r2)
      )
    );
  }

  const muAlpha = (alpha * m1 * m2) / (m1 + alpha * m2);
  const obliqueExponent = 2 - 1.5 * LS_MU_BAR;
  const qRdStar = qRd0 * Math.pow(Math.max(1, mu / Math.max(1e-12, muAlpha)), obliqueExponent);

  return qR / Math.max(1e-6, qRdStar);
}
