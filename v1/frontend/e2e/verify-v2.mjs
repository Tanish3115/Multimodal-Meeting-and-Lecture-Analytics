// Run against the populated local V2 workspace.
import { readFile } from 'node:fs/promises';
import { chromium, expect } from '@playwright/test';

const origin = 'http://127.0.0.1:8019';
const browser = await chromium.launch({
  channel: process.env.PLAYWRIGHT_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined),
});
const page = await browser.newPage({ viewport: { width: 1365, height: 850 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
page.on('response', response => {
  if (response.status() >= 400 && response.url().startsWith(origin)) {
    errors.push(response.status() + ' ' + response.url());
  }
});
try {
  await page.goto(origin);
  await expect(page.getByText('My workspace · V2')).toBeVisible();
  const recordings = await (await page.request.get(origin + '/api/recordings')).json();
  let recording;
  for (const candidate of recordings.filter(item => item.media_type === 'video')) {
    const response = await page.request.get(origin + '/api/recordings/' + candidate.id);
    const detail = await response.json();
    if (detail.slides.length && detail.segments.length) { recording = detail; break; }
  }
  if (!recording) throw new Error('This check needs a saved video with a transcript and slide OCR.');
  await page.getByRole('button', { name: 'List layout' }).click();
  await expect(page.getByRole('button', { name: 'List layout' })).toHaveAttribute('aria-pressed', 'true');
  await page.getByLabel('Search recordings').fill(recording.title);
  await page.getByRole('link', { name: 'Open ' + recording.title, exact: true }).click();
  for (const name of ['Summary', 'Transcript', 'Decisions', 'Action items', 'Risks', 'Translate', 'Study notes', 'Ask AI', 'Slides', 'Evidence search']) {
    const tab = page.getByRole('tab', { name: new RegExp('^' + name) });
    await tab.click();
    await expect(tab).toHaveAttribute('aria-selected', 'true');
    await expect(page.getByRole('tabpanel')).not.toBeEmpty();
    if (name === 'Transcript') {
      await page.getByLabel('Search transcript').fill('zzqvnonexistenttermzzqv');
      await expect(page.getByText('No matching words')).toBeVisible();
    }
    if (name === 'Translate') await expect(page.getByRole('button', { name: 'Translate', exact: true })).toBeEnabled();
    if (name === 'Ask AI') await expect(page.getByLabel('Question about this recording')).toBeVisible();
    if (name === 'Slides') {
      const frame = page.getByRole('img', { name: /Sampled video frame/ }).first();
      await expect.poll(() => frame.evaluate(image => image.naturalWidth)).toBeGreaterThan(0);
      const slide = recording.slides.find(item => item.timestamp > 0);
      if (slide) {
        const jump = page.getByRole('button', { name: /^Play recording at / }).nth(recording.slides.indexOf(slide));
        await jump.click();
        await expect.poll(() => page.locator('video').evaluate(video => video.currentTime)).toBeCloseTo(slide.timestamp, 0);
      }
    }
  }
  await page.getByLabel('Include time-aligned slide text').check();
  await page.getByLabel('Search question').fill(recording.slides[0].text.split(/\s+/).filter(Boolean).slice(0, 8).join(' '));
  await page.getByRole('button', { name: 'Find passages' }).click();
  await expect(page.locator('.evidence-passage').first()).toBeVisible({ timeout: 20000 });
  await page.getByRole('button', { name: /^Jump to slide at / }).first().click();
  await expect(page.getByRole('tabpanel')).toContainText('hashed-dual-encoder');
  await page.getByLabel('Search question').fill('zzqvnonexistenttermzzqv');
  await page.getByRole('button', { name: 'Find passages' }).click();
  await expect(page.getByText(/No matching evidence found/)).toBeVisible();
  await page.getByRole('button', { name: 'Export', exact: true }).click();
  await page.getByLabel('Export format').selectOption('json');
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download export' }).click();
  const file = await downloading;
  const exported = JSON.parse(await readFile(await file.path(), 'utf8'));
  expect(exported.recording.id).toBe(recording.id);
  expect(exported.segments.length).toBe(recording.segments.length);
  const nav = page.getByRole('navigation', { name: 'Main navigation' });
  await nav.getByRole('link', { name: 'New recording' }).click();
  await expect(page.getByRole('button', { name: 'Browse files' })).toBeVisible();
  await nav.getByRole('link', { name: 'Model lab' }).click();
  await expect(page.getByRole('heading', { name: 'V2 evidence search' })).toBeVisible();
  await nav.getByRole('link', { name: 'Settings' }).click();
  await expect(page.getByRole('combobox', { name: /^Color theme/ })).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Open navigation' }).click();
  await nav.getByRole('link', { name: 'Recording library' }).click();
  await expect(page.getByLabel('Search recordings')).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  expect(errors).toEqual([]);
  console.log('Passed desktop and mobile navigation, 10 session tabs, slide playback, custom retrieval and JSON export.');
} finally {
  await browser.close();
}
