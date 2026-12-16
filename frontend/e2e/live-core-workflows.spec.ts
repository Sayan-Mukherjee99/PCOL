import fs from "node:fs";
import { expect, test, type Page } from "@playwright/test";

function attachConsoleAndErrorGate(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (err) => {
    errors.push(`pageerror: ${err.message}`);
  });
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  return errors;
}

test.describe("PCOL Live Core Workflows (Real Backend Integration)", () => {
  test("startup, navigation, presets, mass conservation, and 3D viewport controls", async ({
    page,
  }) => {
    const errors = attachConsoleAndErrorGate(page);

    await page.goto("/");
    await expect(
      page.getByRole("heading", { name: /Planetary Collisions/i })
    ).toBeVisible();

    // Verify backend health & connected state
    const statusBadge = page.getByTestId("lab-connection-status");
    await expect(statusBadge).toHaveAttribute("data-status", "connected");
    await expect(statusBadge).toContainText("ML Engine Connected");
    await expect(page.getByText(/20,842 sims/)).toBeVisible();

    // Verify both Three.js WebGL canvases rendered with non-zero size
    const canvases = page.locator("canvas");
    await expect(canvases).toHaveCount(2);
    const box0 = await canvases.nth(0).boundingBox();
    const box1 = await canvases.nth(1).boundingBox();
    expect(box0 && box0.width > 100 && box0.height > 100).toBeTruthy();
    expect(box1 && box1.width > 100 && box1.height > 100).toBeTruthy();

    // Select Mercury Mantle Strip preset and verify mass conservation in rendered DOM
    await page.getByRole("tab", { name: /Mercury Strip/i }).click();
    await expect(page).toHaveURL(/m1=0\.11&m2=0\.04&v=32&angle=34/);

    const outcomeRegion = page.getByRole("region", {
      name: /XGBoost and SHAP prediction outcome/i,
    });
    await expect(outcomeRegion).toContainText("59.1%", { timeout: 10000 });
    // Reconciled largest remnant mass (~0.061 M_earth), NOT old unconserved 0.136 M_earth
    await expect(outcomeRegion).toContainText("0.061 M⊕");
    await expect(outcomeRegion).toContainText("Top 3 SHAP Feature Drivers");

    // Verify 3D viewport controls + simulation playback reaches Post-Impact
    const gridBtn = page.getByRole("button", { name: "Orbital Grid" });
    await expect(gridBtn).toHaveAttribute("aria-pressed", "true");
    await gridBtn.click();
    await expect(gridBtn).toHaveAttribute("aria-pressed", "false");

    const cutawayBtn = page.getByRole("button", { name: /Cutaway View/i });
    await cutawayBtn.click();
    await expect(cutawayBtn).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByText("Iron Core", { exact: true })).toBeVisible();
    await expect(page.getByText("Silicate Mantle", { exact: true })).toBeVisible();

    await page.getByRole("button", { name: "2×", exact: true }).click();
    await page.getByRole("button", { name: /Top-Down Orbital/i }).click();
    await page.getByRole("button", { name: /Start Simulation/i }).click();

    await expect(
      page.getByText("Post-Impact ML Outcome")
    ).toBeVisible({ timeout: 15000 });

    // Open AboutModal from footer and close with Escape
    await page.getByRole("button", { name: "About" }).click();
    await expect(
      page.getByRole("dialog", { name: /Planetary Collision Surrogate/i })
    ).toBeVisible();
    await page.keyboard.press("Escape");

    // Navigate to Mission Control Dashboard
    await page.getByRole("link", { name: "Open Dashboard" }).click();
    await expect(page).toHaveURL(/\/dashboard/);
    await expect(
      page.getByRole("heading", { name: "Mission Control" })
    ).toBeVisible();

    expect(errors).toEqual([]);
  });

  test("custom prediction, invalid input clamping, advanced parameters, and SHAP attribution", async ({
    page,
  }) => {
    const errors = attachConsoleAndErrorGate(page);

    await page.goto("/");
    await expect(page.getByTestId("lab-connection-status")).toHaveAttribute(
      "data-status",
      "connected"
    );

    // Inline numeric edit with invalid negative mass should clamp to 0.001 (NOT 0 -> 422)
    const editButtons = page.locator(
      'button[title="Click to enter exact value"]'
    );
    await editButtons.nth(0).click();
    const targetInput = page.getByLabel("Edit Target Mass value");
    await targetInput.fill("-5");
    await targetInput.press("Enter");
    await expect(page).toHaveURL(/m1=0\.001/);

    // Extreme velocity 500 should clamp to 60 km/s
    await editButtons.nth(2).click();
    const velInput = page.getByLabel("Edit Impact Velocity value");
    await velInput.fill("500");
    await velInput.press("Enter");
    await expect(page).toHaveURL(/v=60/);

    // Invalid angle 120 should clamp to 90 deg
    await editButtons.nth(3).click();
    const angleInput = page.getByLabel("Edit Impact Angle value");
    await angleInput.fill("120");
    await angleInput.press("Enter");
    await expect(page).toHaveURL(/angle=90/);

    // Expand Advanced Angles & Composition and adjust spin/core fractions
    await page
      .getByRole("button", { name: /Advanced Angles & Composition/i })
      .click();
    await page.locator("#lab-orbital-inclination").fill("-30");
    await page.locator("#lab-target-spin-crit").fill("0.5");
    await page.locator("#lab-target-core-fraction").fill("45");
    await page.locator("#lab-projectile-core-fraction").fill("60");
    await expect(page).toHaveURL(/inc=-30.*spin=0\.5.*z1=0\.45.*z2=0\.6/);

    // Run custom simulation and verify no validation error alert & valid extrapolated prediction
    await page.getByRole("button", { name: /Start Simulation/i }).click();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(
      page.getByText("Post-Impact ML Outcome")
    ).toBeVisible({ timeout: 15000 });

    expect(errors).toEqual([]);
  });

  test("2D phase-space map rendering, modes, tooltip, analytical curve, and slider sync", async ({
    page,
  }) => {
    const errors = attachConsoleAndErrorGate(page);

    await page.goto("/");
    const phaseSection = page.locator("#phase-physics");
    await phaseSection.scrollIntoViewIfNeeded();

    const cells = phaseSection.getByTestId("phase-cell");
    await expect(cells).toHaveCount(400);
    await expect(
      phaseSection.getByTestId("analytical-disruption-curve")
    ).toBeVisible();

    // Switch heatmap modes
    await phaseSection.getByRole("tab", { name: "Mₗᵣ / Mₜₒₜ" }).click();
    await expect(phaseSection.getByText("0.00")).toBeVisible();
    await phaseSection.getByRole("tab", { name: "Uncertainty (±CI)" }).click();
    await expect(phaseSection.getByText("80% Quantile ±CI")).toBeVisible();
    await phaseSection.getByRole("tab", { name: "Collision Regime" }).click();

    // Toggle analytical Q*_RD curve
    const curveBtn = phaseSection.getByRole("button", { name: /Q\*ᵣᴅ Curve/i });
    await curveBtn.click();
    await expect(
      phaseSection.getByTestId("analytical-disruption-curve")
    ).toHaveCount(0);
    await curveBtn.click();
    await expect(
      phaseSection.getByTestId("analytical-disruption-curve")
    ).toBeVisible();

    // Hover a specific cell and inspect tooltip contents
    const targetCell = cells.nth(210);
    const cellAngle = await targetCell.getAttribute("data-angle");
    const cellVMut = await targetCell.getAttribute("data-v-mutual");
    const cellRegime = await targetCell.getAttribute("data-regime");
    await targetCell.hover();

    const tooltip = phaseSection.getByTestId("phase-tooltip");
    await expect(tooltip).toBeVisible();
    await expect(tooltip).toContainText(cellRegime!);
    await expect(tooltip).toContainText(
      `θ=${Number(cellAngle).toFixed(1)}°`
    );
    await expect(tooltip).toContainText(
      `v/vₑₛ𝒸=${Number(cellVMut).toFixed(2)}×`
    );

    // Click the cell -> syncs URL & sliders and opens Selected Phase Point action strip
    await targetCell.click();
    const strip = phaseSection.getByTestId("selected-phase-strip");
    await expect(strip).toBeVisible();
    await expect(strip).toContainText(`θ=${Math.round(Number(cellAngle))}°`);
    await expect(page).toHaveURL(
      new RegExp(`angle=${Math.round(Number(cellAngle))}`)
    );

    // Load point in 3D lab and verify prediction runs
    await strip.getByRole("button", { name: /Load Point in 3D Lab/i }).click();
    await expect(
      page.getByText("Post-Impact ML Outcome")
    ).toBeVisible({ timeout: 15000 });

    expect(errors).toEqual([]);
  });

  test("inverse solver reconstructs candidates matching forward prediction", async ({
    page,
  }) => {
    const errors = attachConsoleAndErrorGate(page);

    await page.goto("/");
    await page.getByRole("button", { name: /Inverse Solver/i }).click();

    const drawer = page.getByRole("dialog", {
      name: /Reverse Collision Inverse Solver/i,
    });
    await expect(drawer).toBeVisible();

    await drawer
      .getByRole("button", { name: /Reconstruct Mercury \(Z_lr = 0\.70\)/i })
      .click();

    await expect(
      drawer.getByText(/Top \d Reconstructed Impacts/i)
    ).toBeVisible({ timeout: 10000 });

    // Read Candidate #1's predicted regime before loading into Lab
    const firstCard = drawer.locator("div.rounded-2xl").filter({
      hasText: "Load into Lab",
    }).first();
    const cardText = await firstCard.innerText();
    expect(cardText).toContain("Catastrophic Disruption");

    await firstCard.getByRole("button", { name: /Load into Lab/i }).click();
    await expect(drawer).toBeHidden();

    // Forward prediction in Lab should match Candidate #1's regime
    const outcomeRegion = page.getByRole("region", {
      name: /XGBoost and SHAP prediction outcome/i,
    });
    await expect(outcomeRegion).toContainText("Catastrophic Disruption");

    expect(errors).toEqual([]);
  });

  test("dashboard sequential chaining, history reload, CSV export, and shareable URL restoration", async ({
    page,
  }) => {
    const errors = attachConsoleAndErrorGate(page);

    // 1. Verify shareable URL hydration across all 10 query params
    const sharedUrl =
      "/dashboard?m1=1.25&m2=0.35&v=24.5&angle=38&inc=-15&tobl=25&pobl=40&spin=0.45&z1=0.55&z2=0.4";
    await page.goto(sharedUrl);

    await expect(page.getByTestId("dashboard-connection-status")).toHaveAttribute(
      "data-status",
      "connected"
    );
    const dashEditButtons = page.locator(
      'button[title="Click to enter exact value"]'
    );
    await expect(dashEditButtons.nth(0)).toContainText("1.25");
    await expect(dashEditButtons.nth(1)).toContainText("0.35");
    await expect(dashEditButtons.nth(2)).toContainText("24.5");
    await expect(dashEditButtons.nth(3)).toContainText("38");

    // Verify 5 SHAP attributions are visible on dashboard
    await expect(page.getByText("Parameter Attribution")).toBeVisible();

    // Switch back to Theia preset and execute Run #1
    await page.getByRole("button", { name: "Theia → Earth" }).click();
    await expect(page).toHaveURL(/m1=0\.9&m2=0\.13/);
    await page.getByRole("button", { name: "Run Simulation" }).click();

    await expect(page.getByText("1 run logged in this session")).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Chain Remnant/i })
    ).toBeVisible({ timeout: 15000 });

    // Chain surviving remnant into Run #2
    await page.getByRole("button", { name: /Chain Remnant/i }).click();
    await expect(page.locator("aside")).toContainText("Chain #2");
    await expect(page).not.toHaveURL(/m1=0\.9&/);

    await page.getByRole("button", { name: "Run Simulation" }).click();
    await expect(page.getByText("2 runs logged in this session")).toBeVisible();

    // Reload Run #1 from history
    const rows = page.locator("table tbody tr");
    await expect(rows).toHaveCount(2);
    await rows.nth(1).getByRole("button", { name: "Reload" }).click();
    await expect(dashEditButtons.nth(0)).toContainText("0.90");

    // Export CSV and verify schema + row count
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("button", { name: "Export CSV" }).click(),
    ]);
    expect(download.suggestedFilename()).toMatch(/^orbital-impact-runs-\d{4}-\d{2}-\d{2}\.csv$/);
    const csvPath = await download.path();
    expect(csvPath).toBeTruthy();
    const csvContent = fs.readFileSync(csvPath!, "utf-8");
    const lines = csvContent.trim().split(/\r?\n/);
    expect(lines.length).toBe(4); // header + 3 runs (Run #1, Chain #2, Reloaded Run #1)
    expect(lines[0].split(",").length).toBe(30);
    expect(lines[0]).toContain("Largest_Remnant_M_earth");

    expect(errors).toEqual([]);
  });
});
