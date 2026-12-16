import fs from "node:fs";
import path from "node:path";
import { defineConfig, devices } from "@playwright/test";

function resolveBackendCommand(): string {
  const repoRoot = path.resolve(process.cwd(), "..");
  const winVenvPython = path.join(repoRoot, "backend", ".venv", "Scripts", "python.exe");
  const posixVenvPython = path.join(repoRoot, "backend", ".venv", "bin", "python");

  let pythonExe = "python";
  if (fs.existsSync(winVenvPython)) {
    pythonExe = `"${winVenvPython}"`;
  } else if (fs.existsSync(posixVenvPython)) {
    pythonExe = `"${posixVenvPython}"`;
  } else if (process.platform === "win32") {
    pythonExe = "py";
  }

  return `${pythonExe} -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir ../backend`;
}

export default defineConfig({
  testDir: "./e2e",
  timeout: 35_000,
  expect: {
    timeout: 12_000,
  },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI
    ? [["github"], ["html", { open: "never" }]]
    : [["list"]],
  use: {
    baseURL: "http://localhost:5173",
    trace: "on-first-retry",
    screenshot: "only-on-failure",
    acceptDownloads: true,
    launchOptions: {
      args: ["--use-gl=angle", "--use-angle=swiftshader"],
    },
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: [
    {
      command: resolveBackendCommand(),
      url: "http://127.0.0.1:8000/api/health",
      reuseExistingServer: !process.env.CI,
      timeout: 60_000,
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5173",
      url: "http://127.0.0.1:5173",
      reuseExistingServer: !process.env.CI,
      timeout: 60_000,
      env: {
        VITE_API_URL: "http://localhost:8000",
      },
    },
  ],
});
