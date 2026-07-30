import { mkdirSync } from "node:fs";
import { firefox } from "playwright";

// Screenshots land in demo/.shots (gitignored). Override with SHOT_DIR.
const SHOT = process.env.SHOT_DIR ?? new URL("../.shots", import.meta.url).pathname;
mkdirSync(SHOT, { recursive: true });
const browser = await firefox.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
await page.goto("http://localhost:4478", { waitUntil: "networkidle" });
await page.screenshot({ path: SHOT + "/vk-1-hero.png" });
await page.locator("#explorer").scrollIntoViewIfNeeded();
await page.waitForTimeout(500);
await page.screenshot({ path: SHOT + "/vk-2-explorer.png" });

// toggle to 1% and EWMA: verdicts must change to FAIL
await page.getByRole("radio", { name: "1% VaR" }).click();
await page.getByRole("radio", { name: /EWMA/ }).click();
await page.waitForTimeout(400);
const kupiec = await page.locator("text=Kupiec · unconditional coverage").locator("xpath=following-sibling::p[1]").textContent();
console.log("EWMA@1% kupiec:", kupiec.trim());
const fails = await page.locator("text=FAIL").count();
console.log("FAIL chips visible:", fails);
await page.screenshot({ path: SHOT + "/vk-3-ewma1.png" });

await page.screenshot({ path: SHOT + "/vk-full.png", fullPage: true });
await page.setViewportSize({ width: 390, height: 844 });
await page.goto("http://localhost:4478", { waitUntil: "networkidle" });
const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
console.log("mobile overflow px:", overflow);
await page.locator("#explorer").scrollIntoViewIfNeeded();
await page.screenshot({ path: SHOT + "/vk-4-mobile.png" });
console.log("errors:", errors.length ? errors : "none");
await browser.close();
