#!/usr/bin/env python3
"""
PPTBuddy Translator GUI - English -> Bangla, side-by-side preview.

Run:  python pptbuddy_gui.py            (keep pptbuddy_translate.py, glossary.csv in the same folder)
"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

import pymupdf as fitz
from PySide6.QtCore import QThread, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

import pptbuddy_translate as T

RENDER_DPI = 150
log = logging.getLogger("pptbuddy")


def pix_to_qimage(pix: fitz.Pixmap) -> QImage:
    return QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()


# --------------------------------------------------------------------------- #
# Background worker
# --------------------------------------------------------------------------- #
class Worker(QThread):
    status = Signal(str)
    progress = Signal(int, int)
    page_done = Signal(int, list)
    finished_ok = Signal(str, list, dict)
    failed = Signal(str)

    def __init__(self, src: Path, out_dir: Path, opts: dict, translators: dict):
        super().__init__()
        self.src, self.out_dir, self.opts, self.translators = src, out_dir, opts, translators
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            o = self.opts
            key = (o["engine"], o["model"])
            if key not in self.translators:
                if o["engine"] == "mock":
                    self.translators[key] = T.MockTranslator()
                else:
                    self.status.emit("Loading translation model... (first run downloads ~1 GB, see the console window)")
                    self.translators[key] = T.NLLBTranslator(o["model"], "auto")
            gl = T.Glossary().load(T.DEFAULT_GLOSSARY)
            eng = T.Engine(self.translators[key], gl, T.Cache(), o["bn_digits"])
            done: list[int] = []
            group_sizes: dict[int, int] = {}

            def on_page(pno: int, pages: list[fitz.Page]) -> None:
                done.append(pno)
                group_sizes[pno] = len(pages)
                images = [pix_to_qimage(page.get_pixmap(dpi=RENDER_DPI, alpha=False)) for page in pages]
                self.page_done.emit(pno, images)

            self.status.emit("Translating...")
            out = T.translate_pdf(
                self.src, self.out_dir, eng, ocr=o["ocr"], inpaint=o["inpaint"], time_limit_min=o["time_limit"],
                progress=lambda d, t: self.progress.emit(d, t), on_page=on_page, should_stop=lambda: self._stop,
            )
            self.finished_ok.emit(str(out) if out else "", done, group_sizes)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
# Page viewer
# --------------------------------------------------------------------------- #
class PageView(QScrollArea):
    """Scrollable page-group viewer; one source page may map to many translated pages."""
    def __init__(self, title: str):
        super().__init__()
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.setStyleSheet("QScrollArea{background:#2b2d31;border:0}")
        self.title = title
        self.images: list[QImage] = []
        self.placeholder = ""
        self.scale_mode = "fit"
        self.content = QWidget()
        self.vbox = QVBoxLayout(self.content)
        self.vbox.setContentsMargins(8, 8, 8, 8)
        self.vbox.setSpacing(16)
        self.labels: list[QLabel] = []
        self.caption_count = 0
        self.setWidget(self.content)

    def show_image(self, img: QImage | None, placeholder: str = "") -> None:
        self.show_images([img] if img is not None else [], placeholder)

    def show_images(self, images: list[QImage] | None, placeholder: str = "",
                    captions: list[str] | None = None) -> None:
        self.images = list(images or [])
        self.placeholder = placeholder
        captions = list(captions or [])
        self.caption_count = sum(1 for caption in captions if caption)
        while self.vbox.count():
            item = self.vbox.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.labels = []
        if self.images:
            for i, _ in enumerate(self.images):
                if i < len(captions) and captions[i]:
                    caption = QLabel(captions[i])
                    caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                    caption.setStyleSheet("color:#ddd;font-size:12px;padding:2px 4px")
                    self.vbox.addWidget(caption)
                label = QLabel()
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setStyleSheet("background:white")
                self.vbox.addWidget(label, 0, Qt.AlignmentFlag.AlignHCenter)
                self.labels.append(label)
        else:
            label = QLabel(placeholder)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("color:#aaa;font-size:15px")
            self.vbox.addWidget(label)
            self.labels.append(label)
        self.refresh()

    def refresh(self) -> None:
        vw = max(self.viewport().width() - 24, 50)
        if not self.images:
            if self.labels:
                self.labels[0].setText(self.placeholder)
                self.labels[0].setFixedSize(vw, max(self.viewport().height() - 16, 100))
            self.content.resize(vw + 16, max(self.viewport().height(), 100))
            return

        content_w = vw + 16
        total_h = 16 + self.caption_count * 22
        for img, label in zip(self.images, self.labels):
            w = vw if self.scale_mode == "fit" else int(img.width() * float(self.scale_mode) * 96 / RENDER_DPI)
            pm = QPixmap.fromImage(img).scaledToWidth(max(w, 50), Qt.TransformationMode.SmoothTransformation)
            label.setPixmap(pm)
            label.setFixedSize(pm.size())
            content_w = max(content_w, pm.width() + 16)
            total_h += pm.height() + self.vbox.spacing()
        self.content.resize(content_w, max(total_h, self.viewport().height()))

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self.refresh()


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PPTBuddy Translator - English to Bangla")
        self.resize(1500, 900)
        self.setAcceptDrops(True)
        self.src: Path | None = None
        self.doc: fitz.Document | None = None
        self.orig_cache: dict[int, QImage] = {}
        self.tr_cache: dict[int, list[QImage]] = {}
        self.output_map: dict[int, list[int]] = {}
        self.done_pages: list[int] = []
        self.out_pdf: Path | None = None
        self.out_dir: Path | None = None
        self.worker: Worker | None = None
        self.translators: dict = {}
        self._syncing = False
        self._build_ui()
        self._update_buttons()

    # ---- UI ---------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)

        row1 = QHBoxLayout()
        self.btn_open = QPushButton("Open PDF / PPTX...")
        self.btn_translate = QPushButton("Translate")
        self.btn_stop = QPushButton("Stop (keep finished pages)")
        self.btn_save_pdf = QPushButton("Save side-by-side PDF")
        self.btn_save_png = QPushButton("Save this page as image")
        self.btn_folder = QPushButton("Open output folder")
        for b in (self.btn_open, self.btn_translate, self.btn_stop, self.btn_save_pdf, self.btn_save_png, self.btn_folder):
            b.setMinimumHeight(32)
            row1.addWidget(b)
        self.btn_translate.setStyleSheet("font-weight:bold")
        v.addLayout(row1)

        row2 = QHBoxLayout()
        self.cb_engine = QComboBox(); self.cb_engine.addItems(["nllb", "mock (layout test)"])
        self.cb_model = QComboBox(); self.cb_model.addItems(["600M", "1.3B"])
        self.sp_time = QDoubleSpinBox(); self.sp_time.setRange(0, 600); self.sp_time.setDecimals(0); self.sp_time.setSuffix(" min")
        self.sp_time.setSpecialValueText("no limit")
        self.cb_ocr = QComboBox(); self.cb_ocr.addItems(["auto", "off", "force"])
        self.cb_inpaint = QComboBox(); self.cb_inpaint.addItems(["auto", "always", "never"])
        self.ck_digits = QCheckBox("Bangla digits")
        for label, w in (("Engine", self.cb_engine), ("Model", self.cb_model), ("Time limit", self.sp_time),
                         ("OCR", self.cb_ocr), ("Background fix", self.cb_inpaint)):
            row2.addWidget(QLabel(label)); row2.addWidget(w)
        row2.addWidget(self.ck_digits)
        row2.addStretch(1)
        self.cb_zoom = QComboBox(); self.cb_zoom.addItems(["Fit width", "50%", "75%", "100%", "150%", "200%"])
        row2.addWidget(QLabel("Zoom")); row2.addWidget(self.cb_zoom)
        v.addLayout(row2)

        # headers + viewers
        self.view_orig = PageView("Original")
        self.view_tr = PageView("Translated")
        split = QSplitter(Qt.Orientation.Horizontal)
        for title, view in (("Original (English)", self.view_orig), ("Translated (Bangla)", self.view_tr)):
            box = QWidget(); bl = QVBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.setSpacing(2)
            h = QLabel(title); h.setAlignment(Qt.AlignmentFlag.AlignCenter); h.setStyleSheet("font-weight:bold;padding:3px")
            bl.addWidget(h); bl.addWidget(view)
            split.addWidget(box)
        split.setSizes([700, 700])
        v.addWidget(split, 1)
        # Vertical scrolling is intentionally independent: the translated side may
        # contain multiple pages while the original side still contains one.
        self.view_orig.horizontalScrollBar().valueChanged.connect(lambda x: self._sync(self.view_tr, x, False))
        self.view_tr.horizontalScrollBar().valueChanged.connect(lambda x: self._sync(self.view_orig, x, False))

        # nav
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("< Prev"); self.btn_next = QPushButton("Next >")
        self.sp_page = QSpinBox(); self.sp_page.setMinimum(1)
        self.lbl_pages = QLabel("/ 0")
        self.progress = QProgressBar(); self.progress.setMinimumWidth(260)
        nav.addWidget(self.btn_prev); nav.addWidget(self.sp_page); nav.addWidget(self.lbl_pages); nav.addWidget(self.btn_next)
        nav.addStretch(1); nav.addWidget(self.progress)
        v.addLayout(nav)
        self.lbl_status = QLabel("Open a PDF (or drag one into this window).")
        v.addWidget(self.lbl_status)

        self.btn_open.clicked.connect(self.choose_file)
        self.btn_translate.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_save_pdf.clicked.connect(self.save_sbs_pdf)
        self.btn_save_png.clicked.connect(self.save_sbs_png)
        self.btn_folder.clicked.connect(self.open_folder)
        self.btn_prev.clicked.connect(lambda: self.sp_page.setValue(self.sp_page.value() - 1))
        self.btn_next.clicked.connect(lambda: self.sp_page.setValue(self.sp_page.value() + 1))
        self.sp_page.valueChanged.connect(self.show_page)
        self.cb_zoom.currentIndexChanged.connect(self.zoom_changed)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=self.btn_prev.click)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=self.btn_next.click)

    def _sync(self, other: PageView, value: int, vertical: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        bar = other.verticalScrollBar() if vertical else other.horizontalScrollBar()
        bar.setValue(value)
        self._syncing = False

    def _update_buttons(self) -> None:
        running = self.worker is not None and self.worker.isRunning()
        has_doc = self.doc is not None
        self.btn_open.setEnabled(not running)
        self.btn_translate.setEnabled(has_doc and not running)
        self.btn_stop.setEnabled(running)
        self.btn_save_pdf.setEnabled(bool(self.out_pdf) and not running)
        self.btn_save_png.setEnabled(bool(self.tr_cache) and has_doc)
        self.btn_folder.setEnabled(self.out_dir is not None)

    # ---- file handling ----------------------------------------------------
    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        urls = [u.toLocalFile() for u in e.mimeData().urls()]
        if urls and not (self.worker and self.worker.isRunning()):
            self.load_file(Path(urls[0]))

    def choose_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Open slides", "", "Slides (*.pdf *.pptx *.ppt)")
        if f:
            self.load_file(Path(f))

    def load_file(self, path: Path) -> None:
        try:
            out_dir = path.parent / "translated"
            if path.suffix.lower() in (".ppt", ".pptx"):
                self.lbl_status.setText("Converting PowerPoint to PDF (LibreOffice)...")
                QApplication.processEvents()
                conv = out_dir / "_converted"
                conv.mkdir(parents=True, exist_ok=True)
                path = T.pptx_to_pdf(path, conv)
            self.doc = fitz.open(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Cannot open", str(e))
            return
        self.src, self.out_dir, self.out_pdf = path, out_dir, None
        self.orig_cache.clear(); self.tr_cache.clear(); self.output_map.clear(); self.done_pages = []
        self.sp_page.blockSignals(True)
        self.sp_page.setMaximum(self.doc.page_count); self.sp_page.setValue(1)
        self.sp_page.blockSignals(False)
        self.lbl_pages.setText(f"/ {self.doc.page_count}")
        self.progress.setValue(0)
        self.lbl_status.setText(f"{path.name} - {self.doc.page_count} pages. Press Translate.")
        self.setWindowTitle(f"PPTBuddy Translator - {path.name}")
        self.show_page()
        self._update_buttons()

    # ---- viewing ----------------------------------------------------------
    def zoom_changed(self) -> None:
        t = self.cb_zoom.currentText()
        mode = "fit" if t.startswith("Fit") else int(t[:-1]) / 100
        for v in (self.view_orig, self.view_tr):
            v.scale_mode = mode
            v.refresh()

    def show_page(self) -> None:
        if not self.doc:
            return
        p = self.sp_page.value() - 1
        if p not in self.orig_cache:
            self.orig_cache[p] = pix_to_qimage(self.doc[p].get_pixmap(dpi=RENDER_DPI, alpha=False))
        self.view_orig.show_images([self.orig_cache[p]], captions=[f"Original page {p + 1}"])
        running = self.worker is not None and self.worker.isRunning()
        translated_images = self.tr_cache.get(p, [])
        translated_labels = []
        for i in range(len(translated_images)):
            if len(translated_images) == 1:
                translated_labels.append(f"Translated page for original page {p + 1}")
            elif i == 0:
                translated_labels.append(f"Translated page {p + 1}A — first part")
            else:
                translated_labels.append(f"Translated page {p + 1}{chr(65 + i)} — continuation")
        self.view_tr.show_images(translated_images,
                                 "Translating..." if running else "Not translated yet",
                                 captions=translated_labels)

    # ---- translation ------------------------------------------------------
    def options(self) -> dict:
        return {
            "engine": "mock" if self.cb_engine.currentText().startswith("mock") else "nllb",
            "model": self.cb_model.currentText(), "time_limit": self.sp_time.value(),
            "ocr": self.cb_ocr.currentText(), "inpaint": self.cb_inpaint.currentText(),
            "bn_digits": self.ck_digits.isChecked(),
        }

    def start(self) -> None:
        if not self.src:
            return
        self.tr_cache.clear(); self.output_map.clear(); self.done_pages = []; self.out_pdf = None
        self.progress.setValue(0)
        self.worker = Worker(self.src, self.out_dir, self.options(), self.translators)
        self.worker.status.connect(self.lbl_status.setText)
        self.worker.progress.connect(lambda d, t: (self.progress.setMaximum(t), self.progress.setValue(d)))
        self.worker.page_done.connect(self.on_page_done)
        self.worker.finished_ok.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()
        self.show_page()
        self._update_buttons()

    def stop(self) -> None:
        if self.worker:
            self.worker.stop()
            self.lbl_status.setText("Stopping after the current page - only fully translated pages will be saved...")

    def on_page_done(self, pno: int, images: list) -> None:
        self.tr_cache[pno] = images
        if pno == self.sp_page.value() - 1:
            self.show_page()
        self._update_buttons()

    def on_finished(self, out: str, pages: list, group_sizes: dict) -> None:
        self.done_pages = pages
        self.output_map.clear()
        next_index = 0
        for pno in pages:
            count = int(group_sizes.get(pno, 1))
            self.output_map[pno] = list(range(next_index, next_index + count))
            next_index += count
        self.out_pdf = Path(out) if out else None
        n = len(pages)
        total = self.doc.page_count if self.doc else n
        if out:
            extra = "" if n == total else f"  (only {n} of {total} pages were fully translated)"
            self.lbl_status.setText(f"Saved: {out}{extra}")
        else:
            self.lbl_status.setText("Nothing was translated.")
        self.show_page()
        self._update_buttons()

    def on_failed(self, msg: str) -> None:
        self.lbl_status.setText("Error: " + msg)
        QMessageBox.critical(self, "Translation failed", msg)
        self._update_buttons()

    # ---- export -----------------------------------------------------------
    def _base_name(self) -> str:
        return Path(T.output_name(self.src)).stem  # always starts with PPTBUDDY

    def save_sbs_pdf(self) -> None:
        if not (self.src and self.out_pdf):
            return
        default = str(self.out_pdf.parent / f"{self._base_name()}_side-by-side.pdf")
        f, _ = QFileDialog.getSaveFileName(self, "Save side-by-side PDF", default, "PDF (*.pdf)")
        if not f:
            return
        a, b, o = fitz.open(self.src), fitz.open(self.out_pdf), fitz.open()
        gap, hdr = 18, 28
        for pno in self.done_pages:
            indices = self.output_map.get(pno, [])
            if not indices:
                continue
            r = a[pno].rect
            for part_no, out_index in enumerate(indices):
                if out_index >= b.page_count:
                    continue
                pg = o.new_page(width=2 * r.width + gap, height=r.height + hdr)
                pg.draw_rect(pg.rect, color=None, fill=(0.9, 0.9, 0.9))
                pg.insert_text((8, 18), "Original (English)" if part_no == 0 else
                               f"Original page {pno + 1} — continuation shown at right",
                               fontsize=10, color=(0.1, 0.1, 0.1))
                pg.insert_text((r.width + gap + 8, 18),
                               f"Translated (Bangla) — part {part_no + 1}/{len(indices)}",
                               fontsize=10, color=(0.1, 0.1, 0.1))
                if part_no == 0:
                    pg.show_pdf_page(fitz.Rect(0, hdr, r.width, hdr + r.height), a, pno)
                else:
                    pg.draw_rect(fitz.Rect(0, hdr, r.width, hdr + r.height),
                                 color=(0.82, 0.82, 0.82), fill=(0.96, 0.96, 0.96))
                    pg.insert_text((18, hdr + 24), "Original page already shown on the previous sheet.",
                                   fontsize=9, color=(0.4, 0.4, 0.4))
                pg.show_pdf_page(fitz.Rect(r.width + gap, hdr, 2 * r.width + gap, hdr + r.height),
                                 b, out_index)
        o.save(f, garbage=3, deflate=True)
        a.close(); b.close(); o.close()
        self.lbl_status.setText(f"Saved side-by-side comparison PDF: {f}")

    def save_sbs_png(self) -> None:
        p = self.sp_page.value() - 1
        if not self.src or p not in self.tr_cache:
            QMessageBox.information(self, "Not ready", "This page has not been translated yet.")
            return
        left = self.orig_cache.get(p)
        rights = self.tr_cache.get(p, [])
        if left is None or not rights:
            return
        gap, hdr, page_gap = 24, 40, 24
        right_w = max(img.width() for img in rights)
        right_h = sum(img.height() for img in rights) + page_gap * (len(rights) - 1)
        w, h = left.width() + gap + right_w, hdr + max(left.height(), right_h)
        canvas = QImage(w, h, QImage.Format.Format_RGB888)
        canvas.fill(QColor("#e6e6e6"))
        pa = QPainter(canvas)
        pa.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        pa.setPen(QColor("#222"))
        pa.drawText(10, 27, "Original (English)")
        pa.drawText(left.width() + gap + 10, 27, "Translated (Bangla)")
        pa.drawImage(0, hdr, left)
        y = hdr
        for img in rights:
            pa.drawImage(left.width() + gap, y, img)
            y += img.height() + page_gap
        pa.end()
        default = str((self.out_dir or self.src.parent) / f"{self._base_name()}_p{p + 1}_side-by-side.png")
        f, _ = QFileDialog.getSaveFileName(self, "Save side-by-side image", default, "PNG (*.png)")
        if f:
            canvas.save(f)
            self.lbl_status.setText(f"Saved image: {f}")

    def open_folder(self) -> None:
        if self.out_dir:
            self.out_dir.mkdir(exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        w.load_file(Path(sys.argv[1]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
