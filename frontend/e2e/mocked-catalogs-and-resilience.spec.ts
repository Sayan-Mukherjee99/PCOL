import { expect, test } from "@playwright/test";

test.describe("PCOL Mocked External Services & Backend Resilience", () => {
  test("mocked NASA Exoplanet Archive & JPL SBDB search and body import", async ({
    page,
  }) => {
    await page.route("**/api/exoplanets*", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          source: "Mocked NASA Exoplanet Archive",
          cached: false,
          count: 2,
          exoplanets: [
            {
              pl_name: "GJ 367 b",
              hostname: "GJ 367",
              pl_bmasse: 0.633,
              pl_rade: 0.699,
              pl_orbper: 0.3219,
              sy_dist: 9.41,
              discoverymethod: "Radial Velocity",
              disc_year: 2021,
              is_super_mercury_candidate: true,
            },
            {
              pl_name: "TRAPPIST-1 e",
              hostname: "TRAPPIST-1",
              pl_bmasse: 0.692,
              pl_rade: 0.92,
              pl_orbper: 6.101,
              sy_dist: 12.43,
              discoverymethod: "Transit",
              disc_year: 2017,
              is_super_mercury_candidate: false,
            },
          ],
        }),
      });
    });

    await page.route("**/api/sbdb/search*", async (route) => {
      const url = new URL(route.request().url());
      const q = (url.searchParams.get("q") || "").toLowerCase();
      const bodies = [
        {
          spkid: "2000001",
          full_name: "1 Ceres (A801 AA)",
          short_name: "Ceres",
          kind: "Dwarf Planet",
          diameter_km: 939.4,
          density_g_cm3: 2.162,
          mass_earth: 0.000157,
          albedo: 0.09,
          orbit_class: "Main-belt Asteroid",
          source: "Mocked NASA/JPL SBDB",
        },
        {
          spkid: "2000016",
          full_name: "16 Psyche (A852 FA)",
          short_name: "Psyche",
          kind: "Metallic Core Asteroid",
          diameter_km: 222.0,
          density_g_cm3: 3.89,
          mass_earth: 0.000004,
          albedo: 0.12,
          orbit_class: "Main-belt Asteroid",
          source: "Mocked NASA/JPL SBDB",
        },
      ].filter((b) => !q || b.full_name.toLowerCase().includes(q));

      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          source: "Mocked NASA/JPL SBDB",
          cached: false,
          count: bodies.length,
          bodies,
        }),
      });
    });

    await page.goto("/dashboard");
    await expect(page.getByTestId("dashboard-connection-status")).toHaveAttribute(
      "data-status",
      "connected"
    );

    // Open catalog modal and filter High-Density Candidates -> import GJ 367 b
    await page.getByRole("button", { name: /Import NASA \/ JPL Body/i }).click();
    const modal = page.getByRole("dialog", { name: /Import Astronomical Body/i });
    await expect(modal).toBeVisible();

    await modal.getByRole("button", { name: /High-Density Candidates/i }).click();
    await expect(modal.getByText("GJ 367 b")).toBeVisible();
    await expect(modal.getByText("TRAPPIST-1 e")).toHaveCount(0);

    await modal.getByRole("button", { name: /GJ 367 b/i }).click();
    await expect(modal).toBeHidden();
    await expect(page).toHaveURL(/m1=0\.633.*z1=0\.55/);
    await expect(page.locator("aside")).toContainText("GJ 367 b");

    // Reopen modal -> Solar System Bodies -> search Ceres -> Set Impactor
    await page.getByRole("button", { name: /Import NASA \/ JPL Body/i }).click();
    await expect(modal).toBeVisible();
    await modal.getByRole("tab", { name: /Solar System Bodies/i }).click();
    await modal.getByPlaceholder(/Search JPL Small-Body Database/i).fill("Ceres");
    await expect(modal.getByText("1 Ceres (A801 AA)")).toBeVisible();
    await modal.getByRole("button", { name: "Set Impactor" }).first().click();

    await expect(page).toHaveURL(/m2=0\.0002/);
    await expect(page.locator("aside")).toContainText("Ceres (projectile)");
  });

  test("live backend catalog proxy schema check (unmocked)", async ({ request }) => {
    const exoResp = await request.get("http://localhost:8000/api/exoplanets?limit=3");
    expect(exoResp.ok()).toBeTruthy();
    const exoJson = await exoResp.json();
    expect(exoJson.count).toBeGreaterThan(0);
    expect(exoJson.exoplanets[0]).toHaveProperty("pl_name");

    const sbdbResp = await request.get("http://localhost:8000/api/sbdb/search?q=Ceres");
    expect(sbdbResp.ok()).toBeTruthy();
    const sbdbJson = await sbdbResp.json();
    expect(sbdbJson.count).toBeGreaterThan(0);
    expect(sbdbJson.bodies[0].short_name).toContain("Ceres");
  });

  test("backend disconnection clears stale results, blocks false history, detects degraded state, and auto-recovers", async ({
    page,
  }) => {
    await page.goto("/dashboard");
    const statusEl = page.getByTestId("dashboard-connection-status");
    await expect(statusEl).toHaveAttribute("data-status", "connected");
    await expect(statusEl).toContainText("API Connected");

    // Verify valid initial prediction is displayed
    const kpiRegion = page.getByRole("region", { name: "Key telemetry metrics" });
    await expect(kpiRegion).toContainText("Partial Accretion");

    // 1. Simulate degraded 503 health/predict failure
    await page.route("**/api/health", (route) =>
      route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Models are not loaded." }),
      })
    );
    await page.route("**/api/predict", (route) =>
      route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Models are not loaded." }),
      })
    );

    await page.getByRole("button", { name: "Run Simulation" }).click();
    await expect(statusEl).toHaveAttribute("data-status", "degraded");
    await expect(statusEl).toContainText("API Degraded");
    await expect(page.getByRole("alert").first()).toContainText("Models are not loaded.");
    // Failed prediction MUST NOT leave stale prediction values or log to history
    await expect(kpiRegion).not.toContainText("Partial Accretion");
    await expect(page.getByText("0 runs logged in this session")).toBeVisible();

    // 2. Simulate complete backend disconnection (network failure)
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await page.route("**/api/**", (route) => route.abort("connectionrefused"));

    await page.getByRole("button", { name: "Run Simulation" }).click();
    await expect(statusEl).toHaveAttribute("data-status", "disconnected");
    await expect(statusEl).toContainText("API Disconnected");
    await expect(page.getByRole("alert").first()).toContainText("unreachable");
    await expect(page.getByText("0 runs logged in this session")).toBeVisible();

    // Verify PhaseSpacePlot also shows clean retry error state when sweep fails
    await page.getByRole("button", { name: "Theia → Earth" }).click();
    await page.getByRole("button", { name: "Mercury Strip" }).click();
    await expect(
      page.getByRole("button", { name: /Retry sweep/i })
    ).toBeVisible({ timeout: 5000 });

    // 3. Restore backend and verify automatic / click recovery
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await page.getByRole("button", { name: "Reconnect" }).click();
    await expect(statusEl).toHaveAttribute("data-status", "connected", {
      timeout: 10000,
    });
    await expect(statusEl).toContainText("API Connected");
    await expect(kpiRegion).toContainText("0.061 M⊕", { timeout: 10000 });

    // Retry sweep and confirm 400 cells recover
    await page.getByRole("button", { name: /Retry sweep/i }).click();
    await expect(page.getByTestId("phase-cell")).toHaveCount(400);
  });
});
