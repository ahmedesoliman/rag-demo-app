#!/usr/bin/env python3
from playwright.sync_api import sync_playwright
import os
import time
import imageio


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main():
    screenshots_dir = os.path.join(os.path.dirname(__file__), "..", "screenshots")
    screenshots_dir = os.path.abspath(screenshots_dir)
    ensure_dir(screenshots_dir)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    file_to_upload = os.path.join(repo_root, "README.md")
    if not os.path.exists(file_to_upload):
        print("README.md not found in repo root; please place a file at README.md")
        return 2

    url = "http://localhost:3000"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()
        print("Opening frontend at", url)
        page.goto(url)

        # Upload file programmatically
        print("Setting file input to:", file_to_upload)
        file_input = page.locator('input[type=file]')
        file_input.set_input_files(file_to_upload)

        # Click Upload
        print("Clicking Upload")
        upload_btn = page.get_by_role("button", name="Upload")
        upload_btn.click()

        # Wait for the uploaded confirmation
        try:
            page.wait_for_selector("text=Document uploaded", timeout=15000)
            print("Upload confirmed in UI")
        except Exception as e:
            print("Timed out waiting for upload confirmation:", e)

        upload_shot = os.path.join(screenshots_dir, "upload.png")
        page.screenshot(path=upload_shot, full_page=True)
        print("Saved upload screenshot:", upload_shot)

        # Ask a question
        question = "What is this repository about?"
        print("Entering question:", question)
        page.fill('input[type="text"]', question)
        ask_btn = page.get_by_role("button", name="Ask")
        ask_btn.click()

        # Wait for an answer to appear
        try:
            page.wait_for_selector("text=Answer:", timeout=15000)
            print("Answer appeared in UI")
        except Exception as e:
            print("Timed out waiting for answer; continuing to screenshot anyway:", e)

        answer_shot = os.path.join(screenshots_dir, "answer.png")
        page.screenshot(path=answer_shot, full_page=True)
        print("Saved answer screenshot:", answer_shot)

        browser.close()

    # Combine into GIF
    gif_path = os.path.join(screenshots_dir, "demo.gif")
    images = []
    for p in [upload_shot, answer_shot]:
        if os.path.exists(p):
            images.append(imageio.imread(p))
    if images:
        imageio.mimsave(gif_path, images, duration=1.5)
        print("Wrote GIF:", gif_path)
        return 0
    else:
        print("No screenshots found; GIF not created")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
