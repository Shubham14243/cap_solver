#!/usr/bin/env python3
"""
Stealth login automation with FREE reCAPTCHA v2 solving.

Flow:
  1. Fill credentials.
  2. Click captcha checkbox.
  3. If challenge grid appears -> solve with local DL model.
  4. Click Login.
  5. Log profile details, wait 5s, click Logout.
"""

import asyncio
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

try:
    from invisible_playwright.async_api import InvisiblePlaywright
except ImportError as exc:
    print(f"Missing dependency: {exc}. Install: pip install invisible-playwright")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("Missing dependency: Pillow. Install: pip install Pillow")
    sys.exit(1)


DEFAULT_CLASS_NAMES = [
    "Bicycle", "Bridge", "Bus", "Car", "Chimney", "Crosswalk",
    "Hydrant", "Motorcycle", "Other", "Palm", "Stair", "Traffic Light",
]


# ===========================================================================
# Tile classifier
# ===========================================================================
class TileClassifier:
    def __init__(self, class_names: Optional[list[str]] = None):
        self.class_names = [c.lower() for c in (class_names or [])]
        self._target_to_idx = {name: i for i, name in enumerate(self.class_names)}

    @staticmethod
    def normalize_target(text: str) -> str:
        t = re.sub(r"\s+", " ", text.lower()).strip()
        for prefix in (
            "please select all images with ",
            "please select all images containing ",
            "select all images containing ",
            "select all images with ",
            "select all squares with ",
            "select all squares containing ",
            "click on all images with ",
            "click all images with ",
            "select all matching ",
            "select all ",
            "please select all ",
        ):
            if t.startswith(prefix):
                t = t[len(prefix):]
                break
        t = t.strip(" .?!")
        # Strip leading articles: "a bus" -> "bus", "an apple" -> "apple"
        for article in ("a ", "an ", "the "):
            if t.startswith(article):
                t = t[len(article):]
                break
        return t

    def resolve_target(self, target: str) -> Optional[int]:
        norm = self.normalize_target(target)
        if not norm:
            return None

        # Build candidate list: raw, singularized, "-es"-stripped
        candidates = [norm]
        if norm.endswith("ies") and len(norm) > 3:
            candidates.append(norm[:-3] + "y")
        if norm.endswith("es") and len(norm) > 2:
            candidates.append(norm[:-2])  # "buses" -> "bus"
        if norm.endswith("s") and not norm.endswith("ss") and len(norm) > 1:
            candidates.append(norm[:-1])
        # Also try singularised raw (in case norm had no article)
        raw_sing = norm
        if raw_sing.endswith("s") and not raw_sing.endswith("ss"):
            raw_sing = raw_sing[:-1]
        if raw_sing not in candidates:
            candidates.append(raw_sing)

        # 1) Exact match on any candidate
        for c in candidates:
            if c in self._target_to_idx:
                return self._target_to_idx[c]

        # 2) Substring match (e.g. "fire hydrant" vs "hydrant")
        for c in candidates:
            for name, idx in self._target_to_idx.items():
                if c in name or name in c:
                    return idx

        # 3) Space-insensitive match (e.g. "traffic light" vs "trafficlight")
        for c in candidates:
            c_ns = c.replace(" ", "")
            for name, idx in self._target_to_idx.items():
                if c_ns == name.replace(" ", ""):
                    return idx

        # 4) Space-insensitive substring (last resort)
        for c in candidates:
            c_ns = c.replace(" ", "")
            for name, idx in self._target_to_idx.items():
                if c_ns in name.replace(" ", "") or name.replace(" ", "") in c_ns:
                    return idx

        return None

    def class_id_to_name(self, cid: int) -> str:
        if 0 <= cid < len(self.class_names):
            return self.class_names[cid]
        return f"<{cid}>"

    async def classify(self, tiles, target: str, threshold: Optional[float] = None):
        return await asyncio.to_thread(self._classify_sync, tiles, target, threshold)

    def _classify_sync(self, tiles, target: str, threshold: Optional[float] = None):
        raise NotImplementedError


class StubTileClassifier(TileClassifier):
    def __init__(self, reason: str = "no model wired"):
        super().__init__(class_names=[])
        self.reason = reason

    async def classify(self, tiles, target: str, threshold: Optional[float] = None):
        return [False] * len(tiles)


def load_class_names_from_json(model_path: str) -> Optional[list[str]]:
    json_path = os.path.splitext(model_path)[0] + ".json"
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        classes = data.get("classes")
        if isinstance(classes, list) and classes:
            return [str(c) for c in classes]
    except Exception:
        pass
    return None


class PyTorchTileClassifier(TileClassifier):
    def __init__(
        self,
        model_path: str,
        class_names: list[str],
        device: str = "cpu",
        input_size: int = 224,
        model_builder=None,
    ):
        super().__init__(class_names=class_names)
        try:
            import torch
            from torchvision import transforms
        except ImportError as exc:
            raise ImportError(
                "PyTorch not installed.\n"
                "  pip install torch torchvision "
                "--index-url https://download.pytorch.org/whl/cpu"
            ) from exc

        self.torch = torch
        self.device = device
        self.input_size = input_size

        try:
            loaded = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            loaded = torch.load(model_path, map_location=device)

        if isinstance(loaded, dict):
            if model_builder is None:
                raise RuntimeError(
                    f"{model_path!r} is a state_dict, not a full model."
                )
            model = model_builder()
            model.load_state_dict(loaded)
            loaded = model

        self.model = loaded.to(device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _raw_logits(self, img):
        x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if isinstance(out, dict):
            out = next(iter(out.values()))
        if out.dim() == 1:
            out = out.unsqueeze(0)
        return out

    def classify_with_probs(self, tiles, target: str,
                            threshold: Optional[float] = None):
        """Returns (preds, probs) where probs is target-class probability per tile."""
        class_id = self.resolve_target(target)
        if class_id is None:
            return [False] * len(tiles), [0.0] * len(tiles)

        preds, probs = [], []
        for img in tiles:
            logits = self._raw_logits(img)
            p = float(self.torch.softmax(logits, dim=1)[0][class_id].item())
            probs.append(p)
            if threshold is None:
                pred = int(logits.argmax(dim=1).item())
                preds.append(pred == class_id)
            else:
                preds.append(p >= threshold)
        return preds, probs

    def _classify_sync(self, tiles, target: str, threshold: Optional[float] = None):
        preds, _ = self.classify_with_probs(tiles, target, threshold)
        return preds


# ===========================================================================
# Config
# ===========================================================================
@dataclass
class Config:
    site_url: str = "https://captest.wasmer.app/"
    email: str = "user@example.com"
    password: str = "SuperSecret123!"
    headless: bool = False
    profile_dir: str = "./browser_profile"
    proxy: Optional[dict] = None
    pre_captcha_wait: int = 15
    between_run_wait: int = 30
    email_selector: str = "input[type='email'], input[name='email']"
    password_selector: str = "input[type='password'], input[name='password']"
    submit_selector: str = "button[type='submit'], input[type='submit']"
    log_file: str = "login_automation.log"
    max_challenge_rounds: int = 6
    captcha_wait_seconds: int = 60
    tile_load_timeout_ms: int = 6000
    classifier_threshold: Optional[float] = 0.2
    debug_screenshot_dir: str = "debug_captcha"
    save_debug_screenshots: bool = False

    post_login_wait_seconds: float = 5.0
    profile_detail_selector: str = "body"
    logout_selectors: list[str] = field(default_factory=lambda: [
        "button:has-text('Logout')",
        "button:has-text('Log out')",
        "button:has-text('Sign out')",
        "button:has-text('Log Out')",
        "a:has-text('Logout')",
        "a:has-text('Log out')",
        "a:has-text('Sign out')",
        "a:has-text('Log Out')",
        "[href*='logout' i]",
        "[href*='signout' i]",
        "[data-action='logout']",
        "[data-testid='logout']",
    ])

    tile_classifier: TileClassifier = field(default_factory=StubTileClassifier)


# ===========================================================================
# Logging / input helpers
# ===========================================================================
def setup_logging(config: Config) -> logging.Logger:
    logger = logging.getLogger("LoginAutomation")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"
    ))
    fh = logging.FileHandler(config.log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    ))
    logger.addHandler(console)
    logger.addHandler(fh)
    return logger


async def human_type(page, selector: str, text: str, logger: logging.Logger) -> None:
    await page.click(selector)
    for char in text:
        await page.keyboard.type(char, delay=max(8, int(random.gauss(120, 35))))


async def pause(seconds: float, reason: str, logger: logging.Logger) -> None:
    logger.info("Pausing %.1fs (%s)", seconds, reason)
    await asyncio.sleep(seconds)


# ===========================================================================
# Frame discovery
# ===========================================================================
async def _find_anchor_frame(page, timeout_ms: int = 12000):
    deadline = asyncio.get_event_loop().time() + timeout_ms / 1000
    while True:
        for fr in page.frames:
            if "recaptcha/api2/anchor" in (fr.url or ""):
                return fr
        for fr in page.frames:
            try:
                if await fr.locator("#recaptcha-anchor").count() > 0:
                    return fr
            except Exception:
                pass
        if asyncio.get_event_loop().time() >= deadline:
            return None
        await asyncio.sleep(0.25)


async def _anchor_checked(anchor) -> bool:
    if anchor is None:
        return False
    try:
        return await anchor.locator("#recaptcha-anchor").get_attribute(
            "aria-checked", timeout=400
        ) == "true"
    except Exception:
        return False


async def _anchor_expired(anchor) -> bool:
    """True if the anchor frame shows 'Verification challenge expired'."""
    if anchor is None:
        return False
    try:
        text = await anchor.locator("body").inner_text(timeout=1000)
        return "expired" in text.lower()
    except Exception:
        return False


async def _scan_for_grid(page):
    for fr in page.frames:
        try:
            if await fr.locator("td.rc-imageselect-tile").count() > 0:
                return fr
        except Exception:
            pass
    return None


async def find_challenge_grid(page, timeout_ms: int = 5000):
    deadline = asyncio.get_event_loop().time() + timeout_ms / 1000
    while True:
        fr = await _scan_for_grid(page)
        if fr is not None:
            return fr
        if asyncio.get_event_loop().time() >= deadline:
            return None
        await asyncio.sleep(0.25)


async def challenge_present(page) -> bool:
    return await _scan_for_grid(page) is not None


async def captcha_widget_present(page, timeout: int = 8000) -> bool:
    if await _find_anchor_frame(page, timeout_ms=500) is not None:
        return True
    try:
        await page.wait_for_selector(
            "div.g-recaptcha, iframe[src*='recaptcha/api2/anchor']",
            state="attached",
            timeout=timeout,
        )
        return True
    except Exception:
        return False


async def click_checkbox_in_frame(page, frame, logger: logging.Logger) -> None:
    anchor = frame.locator("#recaptcha-anchor")
    await anchor.wait_for(state="attached", timeout=10000)

    try:
        if await anchor.get_attribute("aria-checked", timeout=2000) == "true":
            logger.info("Checkbox already checked")
            return
    except Exception:
        pass

    try:
        box = await anchor.bounding_box()
        if box:
            cx = box["x"] + box["width"] * random.uniform(0.45, 0.55)
            cy = box["y"] + box["height"] * random.uniform(0.45, 0.55)
            await page.mouse.move(cx, cy, steps=random.randint(8, 15))
            await asyncio.sleep(random.uniform(0.15, 0.35))
    except Exception as exc:
        logger.debug("Hover prep failed: %s", exc)

    try:
        await anchor.click(timeout=6000)
        logger.info("Checkbox clicked (normal)")
    except Exception as exc:
        logger.warning("Normal click failed (%s) — trying force click", exc)
        await anchor.click(force=True, timeout=6000)
        logger.info("Checkbox clicked (force)")


# ===========================================================================
# Diagnostics
# ===========================================================================
async def _dump_all_frames(page, logger: logging.Logger) -> None:
    logger.error("=== All frames on page ===")
    for i, fr in enumerate(page.frames):
        url = (fr.url or "")[:110]
        try:
            text = await fr.locator("body").inner_text(timeout=1000)
            text_snip = text.replace("\n", " ").strip()[:160]
        except Exception:
            text_snip = "<read failed>"
        try:
            tile_count = await fr.locator("td.rc-imageselect-tile").count()
        except Exception:
            tile_count = -1
        logger.error("  [%d] %s | tiles=%d | %s",
                     i, url, tile_count, text_snip)


# ===========================================================================
# Fast tile loading / selection checks
# ===========================================================================
async def _tiles_loaded(frame) -> bool:
    """DOM check: every tile has an <img> that finished loading."""
    try:
        return await frame.evaluate("""() => {
            const tiles = document.querySelectorAll('td.rc-imageselect-tile');
            if (!tiles.length) return false;
            for (const tile of tiles) {
                const img = tile.querySelector('img');
                if (!img || !img.src || !img.complete || img.naturalWidth === 0) {
                    return false;
                }
            }
            return true;
        }""")
    except Exception:
        return False


async def _get_selected_tile_indices(frame) -> set[int]:
    """Return indices of tiles that are currently checked/selected."""
    try:
        result = await frame.evaluate("""() => {
            const tiles = document.querySelectorAll('td.rc-imageselect-tile');
            const out = [];
            tiles.forEach((tile, i) => {
                const cb = tile.querySelector('.rc-imageselect-checkbox');
                const isChecked =
                    (cb && cb.className && String(cb.className).includes('checked')) ||
                    (tile.className && String(tile.className).includes('selected')) ||
                    tile.getAttribute('aria-checked') === 'true' ||
                    tile.getAttribute('aria-selected') === 'true';
                if (isChecked) out.push(i);
            });
            return out;
        }""")
        return set(result or [])
    except Exception:
        return set()


async def _challenge_warning(frame) -> str:
    """Lowercase full text of the challenge frame (for warning detection)."""
    try:
        return (await frame.locator("body").inner_text(timeout=1500) or "").lower()
    except Exception:
        return ""


# ===========================================================================
# Tile extraction
# ===========================================================================
async def extract_tiles(frame, anchor, cfg: Config, logger: logging.Logger):
    """
    Returns:
      - "SOLVED"  -> anchor became checked while waiting
      - None      -> extraction failed / placeholder state
      - (tiles, target, grid, hashes) -> success
    """

    # (1) Wait for images to load — anchor polled only every ~600ms
    start = asyncio.get_event_loop().time()
    deadline = start + cfg.tile_load_timeout_ms / 1000
    anchor_poll_every = 0.6
    last_anchor_check = start - anchor_poll_every

    while asyncio.get_event_loop().time() < deadline:
        if await _tiles_loaded(frame):
            break
        now = asyncio.get_event_loop().time()
        if now - last_anchor_check >= anchor_poll_every:
            last_anchor_check = now
            if await _anchor_checked(anchor):
                return "SOLVED"
        await asyncio.sleep(0.15)

    # (2) Brief settle after loading (paint might lag decode)
    await asyncio.sleep(0.3)

    if await _anchor_checked(anchor):
        return "SOLVED"

    # (3) Read prompt text
    try:
        target = await frame.locator(
            ".rc-imageselect-desc-no-canonical, .rc-imageselect-desc"
        ).inner_text(timeout=3000)
    except Exception:
        target = ""
        logger.warning("Could not read challenge prompt text")

    # (4) Count tiles
    cells = frame.locator("td.rc-imageselect-tile")
    n = await cells.count()
    if n == 0:
        logger.error("0 tiles in frame — cannot extract")
        return None

    grid = 4 if n == 16 else (3 if n == 9 else 3)

    # (5) Scroll the WHOLE table into view once (not per tile)
    try:
        await frame.locator("table.rc-imageselect-table").scroll_into_view_if_needed(
            timeout=2000
        )
    except Exception:
        pass

    # (6) Extract tiles — 9 screenshots, once
    tiles = []
    for i in range(n):
        try:
            png = await cells.nth(i).screenshot(timeout=5000)
            tiles.append(Image.open(io.BytesIO(png)))
        except Exception as exc:
            logger.warning("Tile %d screenshot failed: %s", i, exc)
            return None

    # (7) Fast hash from bytes (already in memory — no extra API calls)
    hashes = [hashlib.md5(t.tobytes()).hexdigest()[:8] for t in tiles]

    # (8) Placeholder state = all tiles identical
    if len(hashes) > 1 and len(set(hashes)) == 1:
        logger.warning(
            "All %d tiles identical (%s) — likely placeholder/transition state",
            len(hashes), hashes[0],
        )
        if await _anchor_checked(anchor):
            return "SOLVED"
        return None

    logger.info("Extracted %d tiles (grid %dx%d), target=%r",
                n, grid, grid, target)
    logger.info("Tile hashes: %s", hashes)
    return tiles, target, grid, hashes


async def _save_debug_grid(frame, cfg: Config, round_num: int,
                           logger: logging.Logger) -> None:
    if not cfg.save_debug_screenshots:
        return
    try:
        os.makedirs(cfg.debug_screenshot_dir, exist_ok=True)
        shot = await frame.locator("table.rc-imageselect-table").screenshot()
        ts = int(time.time())
        path = os.path.join(cfg.debug_screenshot_dir,
                            f"round_{round_num}_{ts}.png")
        with open(path, "wb") as f:
            f.write(shot)
        logger.info("Saved debug grid screenshot: %s", path)
    except Exception as exc:
        logger.debug("Debug screenshot failed: %s", exc)


# ===========================================================================
# DL solver
# ===========================================================================
async def solve_with_dl(page, cfg: Config, classifier: TileClassifier,
                        max_rounds: int, anchor, logger: logging.Logger) -> bool:
    effective_threshold = cfg.classifier_threshold
    restarts = 0
    max_restarts = 2
    previous_selection_sig = None

    for r in range(1, max_rounds + 1):
        # (A) Expiry check
        if await _anchor_expired(anchor):
            restarts += 1
            if restarts > max_restarts:
                logger.error("Challenge expired %d times — giving up", restarts)
                return False
            logger.warning(
                "Challenge expired — restarting checkbox (attempt %d/%d)",
                restarts, max_restarts,
            )
            try:
                await click_checkbox_in_frame(page, anchor, logger)
            except Exception as exc:
                logger.exception("Re-click failed: %s", exc)
                return False
            await asyncio.sleep(1.5)
            if await _anchor_checked(anchor):
                logger.info("✅ Anchor checked after restart")
                return True
            previous_selection_sig = None
            continue

        # (B) Anchor already checked?
        if await _anchor_checked(anchor):
            logger.info("✅ Anchor shows green check at start of round %d", r)
            return True

        # (C) Find grid
        frame = await find_challenge_grid(page, timeout_ms=5000)
        if frame is None:
            if await _anchor_checked(anchor):
                logger.info("✅ Grid gone + anchor checked — solved")
            else:
                logger.info("Grid gone at round %d — treating as solved", r)
            return True

        logger.info("Round %d: solving in frame %s", r, (frame.url or "")[:90])
        await _save_debug_grid(frame, cfg, r, logger)

        # (D) Extract
        extracted = await extract_tiles(frame, anchor, cfg, logger)
        if extracted == "SOLVED":
            logger.info("✅ Solved during tile extraction (round %d)", r)
            return True
        if extracted is None:
            if await _anchor_expired(anchor):
                logger.warning("Expired during extraction — will restart")
                continue
            logger.error("Tile extraction failed — dumping all frames")
            await _dump_all_frames(page, logger)
            return False

        tiles, target, _grid, _hashes = extracted

        # (E) Resolve target
        class_id = classifier.resolve_target(target)
        if class_id is None:
            logger.error(
                "Cannot map target %r to any model class.\n"
                "  normalized: %r\n"
                "  model classes: %s",
                target, classifier.normalize_target(target),
                classifier.class_names,
            )
            return False
        logger.info("Target %r -> class_id=%d (%s)",
                    target, class_id, classifier.class_id_to_name(class_id))

        # (F) Classify
        probs = None
        if isinstance(classifier, PyTorchTileClassifier):
            preds, probs = classifier.classify_with_probs(
                tiles, target, threshold=effective_threshold
            )
            logger.info(
                "Tile probabilities (%s): %s",
                classifier.class_id_to_name(class_id),
                [f"{p:.2f}" for p in probs],
            )
        else:
            preds = await classifier.classify(
                tiles, target, threshold=effective_threshold
            )

        clicked_indices = [i for i, hit in enumerate(preds) if hit]

        if not clicked_indices:
            if await _anchor_checked(anchor):
                logger.info("✅ No tiles, anchor checked — solved")
                return True
            logger.warning(
                "Model predicted no %s tiles (threshold=%s)",
                classifier.class_id_to_name(class_id), effective_threshold,
            )
            await _dump_all_frames(page, logger)
            return False

        # ----- Skip tiles already selected from previous round -----
        already_selected = await _get_selected_tile_indices(frame)
        if already_selected:
            logger.info("Tiles already selected from previous round: %s",
                        sorted(already_selected))

        to_click = [i for i in clicked_indices if i not in already_selected]
        skipped = [i for i in clicked_indices if i in already_selected]
        if skipped:
            logger.info(
                "Skipping already-selected tiles %s "
                "(clicking them would DESELECT them)",
                skipped,
            )

        # ----- Detect stuck selection (no change across rounds) -----
        selection_sig = frozenset(already_selected | set(clicked_indices))
        if selection_sig == previous_selection_sig and already_selected:
            logger.warning("Selection unchanged from previous round — stuck")
            if probs is not None:
                lowest = min(
                    already_selected,
                    key=lambda i: probs[i] if i < len(probs) else 0.0,
                )
                logger.info(
                    "Deselecting lowest-prob tile %d (prob=%s) to change answer",
                    lowest,
                    f"{probs[lowest]:.2f}" if lowest < len(probs) else "?",
                )
                cells = frame.locator("td.rc-imageselect-tile")
                try:
                    await cells.nth(lowest).click(timeout=3000)
                    already_selected = already_selected - {lowest}
                    to_click = [i for i in clicked_indices
                                if i not in already_selected and i != lowest]
                    await asyncio.sleep(0.3)
                except Exception as exc:
                    logger.warning("Deselect tile %d failed: %s", lowest, exc)
        previous_selection_sig = selection_sig

        # (H) Click NEW tiles only
        if to_click:
            logger.info("Clicking %d new tiles at positions %s",
                        len(to_click), to_click)
            cells = frame.locator("td.rc-imageselect-tile")
            for idx in to_click:
                try:
                    await cells.nth(idx).click(timeout=3000)
                except Exception as exc:
                    logger.warning("Tile %d click failed: %s", idx, exc)
                await asyncio.sleep(random.uniform(0.15, 0.35))
        else:
            logger.info("No new tiles to click — selection unchanged, "
                        "will verify anyway")

        # (I) Click verify
        try:
            await frame.locator("#recaptcha-verify-button").click(timeout=5000)
        except Exception as exc:
            logger.warning("Verify click failed: %s", exc)
            if await _anchor_checked(anchor):
                logger.info("✅ Anchor checked before verify click — solved")
                return True
            return False

        # (J) Poll for success
        await asyncio.sleep(0.5)
        solved = False
        for _ in range(14):
            if await _anchor_checked(anchor):
                solved = True
                break
            try:
                tile_count = await frame.locator("td.rc-imageselect-tile").count()
            except Exception:
                tile_count = 0
            if tile_count == 0:
                await asyncio.sleep(0.5)
                solved = True
                break
            await asyncio.sleep(0.5)

        if solved:
            logger.info("✅ Challenge solved in round %d", r)
            return True

        if await _anchor_expired(anchor):
            logger.warning("Challenge expired mid-round")
            continue

        # ----- React to reCAPTCHA's warning text -----
        warn = await _challenge_warning(frame)
        if "please select all matching" in warn:
            if effective_threshold is not None:
                new_t = max(0.05, effective_threshold * 0.5)
                if new_t < effective_threshold:
                    logger.warning(
                        "reCAPTCHA says 'please select all matching' — "
                        "model missed tiles. Lowering threshold %.2f -> %.2f",
                        effective_threshold, new_t,
                    )
                    effective_threshold = new_t
                else:
                    logger.warning(
                        "reCAPTCHA says 'please select all matching' — "
                        "threshold already at minimum (%.2f)",
                        effective_threshold,
                    )
        elif "try again" in warn or "incorrect" in warn:
            logger.warning(
                "reCAPTCHA says 'try again' — one or more selections are "
                "wrong. Next round will attempt to deselect lowest-prob tile."
            )

        logger.info("Round %d done — challenge continues", r)

    logger.error("Exhausted %d rounds without solving", max_rounds)
    return False


# ===========================================================================
# CAPTCHA orchestrator
# ===========================================================================
async def handle_captcha(page, cfg: Config, logger: logging.Logger) -> bool:
    anchor = await _find_anchor_frame(page, timeout_ms=6000)

    if anchor is not None and await _anchor_checked(anchor):
        logger.info("✅ Anchor already checked — no action needed")
        return True

    existing = await _scan_for_grid(page)
    if existing is not None:
        logger.info("Grid already visible — solving directly")
        if isinstance(cfg.tile_classifier, StubTileClassifier):
            logger.error("No DL model wired (%s)", cfg.tile_classifier.reason)
            return False
        return await solve_with_dl(page, cfg, cfg.tile_classifier,
                                   cfg.max_challenge_rounds, anchor, logger)

    if anchor is None:
        logger.error("No reCAPTCHA anchor frame found")
        await _dump_all_frames(page, logger)
        return False
    logger.info("Anchor frame found: %s", (anchor.url or "")[:90])

    try:
        await click_checkbox_in_frame(page, anchor, logger)
    except Exception as exc:
        logger.exception("Checkbox click failed: %s", exc)
        await _dump_all_frames(page, logger)
        return False

    grid_frame = None
    checked = False
    start = asyncio.get_event_loop().time()
    last_log = start
    wait_s = cfg.captcha_wait_seconds

    while asyncio.get_event_loop().time() - start < wait_s:
        grid_frame = await _scan_for_grid(page)
        if grid_frame is not None:
            logger.info("Grid appeared after %.1fs",
                        asyncio.get_event_loop().time() - start)
            break
        if await _anchor_checked(anchor):
            checked = True
            logger.info("Anchor checked after %.1fs",
                        asyncio.get_event_loop().time() - start)
            break
        elapsed = asyncio.get_event_loop().time() - start
        if elapsed - last_log >= 5.0:
            last_log = elapsed
            logger.info("Waiting for reCAPTCHA... %.1fs", elapsed)
        await asyncio.sleep(0.3)

    if grid_frame is None and not checked:
        logger.error("Timeout (%ds) — no grid and checkbox not checked", wait_s)
        await _dump_all_frames(page, logger)
        return False

    if grid_frame is None and checked:
        logger.info("✅ Checkbox passed with no challenge")
        return True

    if isinstance(cfg.tile_classifier, StubTileClassifier):
        logger.error("No DL model wired (%s)", cfg.tile_classifier.reason)
        return False

    return await solve_with_dl(page, cfg, cfg.tile_classifier,
                               cfg.max_challenge_rounds, anchor, logger)


# ===========================================================================
# Post-login: profile details + logout
# ===========================================================================
async def log_profile_details(page, cfg: Config, logger: logging.Logger) -> None:
    logger.info("=== Profile page details ===")
    logger.info("URL: %s", page.url)

    for sel in (
        "[data-email]", ".user-email", ".profile-email", "#user-email",
        "[data-name]", ".user-name", ".profile-name", "#user-name",
        ".user-profile", ".profile-info", "#profile", "main",
    ):
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0:
                txt = await loc.inner_text(timeout=1500)
                if txt and txt.strip():
                    logger.info("Profile field %s: %s",
                                sel, txt.strip()[:400].replace("\n", " | "))
        except Exception:
            pass

    try:
        body = await page.locator(cfg.profile_detail_selector).inner_text(
            timeout=3000
        )
        logger.info("Full page text (trimmed): %s",
                    body.strip().replace("\n", " | ")[:1500])
    except Exception as exc:
        logger.warning("Could not read page text: %s", exc)

    if cfg.save_debug_screenshots:
        try:
            os.makedirs(cfg.debug_screenshot_dir, exist_ok=True)
            shot = await page.screenshot()
            path = os.path.join(cfg.debug_screenshot_dir,
                                f"post_login_{int(time.time())}.png")
            with open(path, "wb") as f:
                f.write(shot)
            logger.info("Saved post-login screenshot: %s", path)
        except Exception:
            pass


async def click_logout(page, cfg: Config, logger: logging.Logger) -> bool:
    logger.info("Looking for logout button...")
    for sel in cfg.logout_selectors:
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible():
                await loc.click(timeout=5000)
                logger.info("Logout clicked via selector: %s", sel)
                try:
                    await page.wait_for_load_state("networkidle", timeout=10000)
                except Exception:
                    pass
                return True
        except Exception as exc:
            logger.debug("Logout selector %s failed: %s", sel, exc)

    logger.warning("No logout button matched any configured selector")
    await _dump_all_frames(page, logger)
    return False


async def looks_logged_in(page, logger: logging.Logger) -> bool:
    await asyncio.sleep(1.5)
    url = page.url.lower()
    if any(k in url for k in ("dashboard", "account", "welcome", "home")):
        logger.info("URL suggests success: %s", page.url)
        return True
    try:
        await page.wait_for_selector(
            "[data-logged-in], .logout, a[href*='logout'], .user-profile",
            timeout=3000,
        )
        logger.info("Logged-in marker found")
        return True
    except Exception:
        return False


# ===========================================================================
# Main flow
# ===========================================================================
async def run_login(config: Config, logger: logging.Logger) -> None:
    logger.info("=" * 60)
    logger.info("Login for %s", config.site_url)

    os.makedirs(config.profile_dir, exist_ok=True)
    launch_kwargs = {"profile_dir": config.profile_dir, "headless": config.headless}
    if config.proxy:
        launch_kwargs["proxy"] = config.proxy

    try:
        async with InvisiblePlaywright(**launch_kwargs) as browser:
            page = await browser.new_page()
            await page.goto(config.site_url, wait_until="domcontentloaded")
            await pause(1.0, "page settle", logger)
            await pause(config.pre_captcha_wait, "pre-captcha pacing", logger)

            await human_type(page, config.email_selector, config.email, logger)
            await pause(0.4, "email→password", logger)
            await human_type(page, config.password_selector, config.password, logger)
            await pause(0.8, "password→captcha", logger)

            if await captcha_widget_present(page):
                if not await handle_captcha(page, config, logger):
                    logger.error("Captcha pre-submit failed")
                    return
            await pause(0.5, "post-captcha settle", logger)

            try:
                await page.click(config.submit_selector, timeout=8000)
                logger.info("Login button clicked")
            except Exception as exc:
                logger.exception("Login click failed: %s", exc)
                return
            try:
                await page.wait_for_load_state("networkidle", timeout=15_000)
            except Exception:
                logger.warning("networkidle not reached")

            if await challenge_present(page):
                logger.warning("Post-submit challenge detected")
                if await handle_captcha(page, config, logger):
                    await pause(1.0, "post-solve settle", logger)
                    try:
                        await page.click(config.submit_selector, timeout=8000)
                        logger.info("Re-submitted after captcha solve")
                        await page.wait_for_load_state("networkidle", timeout=15_000)
                    except Exception:
                        logger.warning("Re-submit click failed")

            logged_in = await looks_logged_in(page, logger)
            logger.info("Login successful: %s", logged_in)

            await log_profile_details(page, config, logger)
            await pause(config.post_login_wait_seconds,
                        "post-login wait before logout", logger)

            logged_out = await click_logout(page, config, logger)
            if logged_out:
                logger.info("✅ Logged out")
            else:
                logger.warning("Logout not confirmed")

            await pause(config.between_run_wait, "between-run spacing", logger)

    except Exception as exc:
        logger.exception("Fatal: %s", exc)
    finally:
        logger.info("Login automation finished")
        logger.info("=" * 60)


def main() -> None:
    config = Config()
    config.site_url = os.getenv("SITE_URL", config.site_url)
    config.email = os.getenv("SITE_EMAIL", config.email)
    config.password = os.getenv("SITE_PASSWORD", config.password)
    config.headless = os.getenv("HEADLESS", str(config.headless)).lower() == "true"

    thresh_env = os.getenv("CLASSIFIER_THRESHOLD")
    if thresh_env:
        try:
            config.classifier_threshold = float(thresh_env)
        except ValueError:
            pass

    if os.getenv("SAVE_DEBUG_SCREENSHOTS", "").lower() in ("1", "true", "yes"):
        config.save_debug_screenshots = True

    logger = setup_logging(config)

    model_path = os.getenv("MODEL_PATH", "./model-2.0.pt")

    loaded_classes = load_class_names_from_json(model_path)
    if loaded_classes:
        logger.info("Class names auto-loaded from %s.json: %s",
                    os.path.splitext(model_path)[0], loaded_classes)
        class_names = loaded_classes
    else:
        class_names = DEFAULT_CLASS_NAMES

    try:
        config.tile_classifier = PyTorchTileClassifier(
            model_path=model_path,
            class_names=class_names,
            device=os.getenv("DEVICE", "cpu"),
        )
        logger.info("DL tile classifier loaded from %s", model_path)

        try:
            dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
            result = config.tile_classifier._classify_sync(
                [dummy], "select all images with bridges",
                threshold=config.classifier_threshold,
            )
            logger.info("Model warm-up OK: dummy prediction = %s", result)
        except Exception as exc:
            logger.exception("Model warm-up FAILED: %s", exc)
            config.tile_classifier = StubTileClassifier(f"warmup failed: {exc}")

    except ImportError as exc:
        logger.warning("DL solving disabled: %s", exc)
        config.tile_classifier = StubTileClassifier(str(exc))
    except Exception as exc:
        logger.exception("Failed to load DL model from %s: %s", model_path, exc)
        config.tile_classifier = StubTileClassifier(f"load failed: {exc}")

    try:
        asyncio.run(run_login(config, logger))
    except KeyboardInterrupt:
        logger.info("Interrupted")
        sys.exit(1)


if __name__ == "__main__":
    main()