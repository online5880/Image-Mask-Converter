#!/usr/bin/env python3
"""
이미지를 흑백 마스크(PNG, 알파 포함)로 변환합니다.

사용 예시
--------
python convert.py image.png mask.png
python convert.py image.png mask.png --threshold 140
python convert.py image.png mask.png --invert
python convert.py --gui
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def load_image_data(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """이미지에서 그레이스케일 값과 (있다면) 알파 채널을 반환합니다."""
    with Image.open(path) as img:
        has_alpha = "A" in img.getbands()
        alpha_channel = (
            np.asarray(img.getchannel("A"), dtype=np.uint8) if has_alpha else None
        )
        grayscale = np.asarray(img.convert("L"), dtype=np.uint8)
    return grayscale, alpha_channel


def otsu_threshold(values: np.ndarray) -> int:
    """그레이스케일 이미지에 대한 오쓰(Otsu) 임계값을 계산합니다."""
    histogram, _ = np.histogram(values, bins=256, range=(0, 256))
    total = values.size
    sum_total = np.dot(np.arange(256), histogram)

    weight_bg = 0
    sum_bg = 0
    max_between = 0.0
    threshold = 0

    for level in range(256):
        weight_bg += histogram[level]
        if weight_bg == 0:
            continue

        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += level * histogram[level]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg

        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > max_between:
            max_between = between
            threshold = level

    return threshold


def build_mask(
    values: np.ndarray,
    threshold: Optional[int],
    invert: bool,
    alpha: Optional[np.ndarray],
) -> Tuple[Image.Image, int]:
    """생성된 마스크 이미지와 적용된 임계값을 반환합니다."""
    if threshold is None:
        threshold = otsu_threshold(values)

    mask_array = np.where(values > threshold, 255, 0).astype(np.uint8)
    if invert:
        mask_array = 255 - mask_array

    rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
    rgb[mask_array == 255] = 255

    if alpha is not None:
        combined_alpha = ((alpha.astype(np.uint16) * mask_array.astype(np.uint16)) // 255).astype(np.uint8)
        rgba = np.dstack((rgb, combined_alpha[..., None]))
        return Image.fromarray(rgba, mode="RGBA"), threshold

    rgba = np.dstack((rgb, mask_array[..., None]))
    return Image.fromarray(rgba, mode="RGBA"), threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="이미지를 이진 마스크로 변환합니다.")
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="원본 이미지 경로 (예: image.png)",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="출력 마스크 저장 경로 (예: mask.png)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="수동 임계값 [0~255]. 지정하지 않으면 자동(Otsu)으로 계산합니다.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="마스크 색상을 반전합니다.",
    )
    parser.add_argument(
        "--keep-alpha",
        action="store_true",
        default=True,
        help="원본 이미지에 알파가 있을 경우 그대로 유지합니다.",
    )
    parser.add_argument(
        "--drop-alpha",
        action="store_false",
        dest="keep_alpha",
        help="원본 알파를 복사하지 않습니다.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="GUI(그래픽 인터페이스)를 실행합니다. 위치 인수는 무시됩니다.",
    )
    return parser.parse_args()


def convert_to_mask(
    input_path: Path,
    output_path: Path,
    threshold: Optional[int],
    invert: bool,
    keep_alpha: bool,
) -> Tuple[int, bool]:
    """이미지를 마스크로 변환하여 디스크에 저장합니다.

    사용한 임계값과 원본 알파 채널을 유지했는지 여부를 반환합니다.
    """
    if threshold is not None and not 0 <= threshold <= 255:
        raise ValueError("임계값은 0 이상 255 이하의 정수여야 합니다.")

    input_path = Path(input_path)
    output_path = Path(output_path)

    gray_values, alpha_channel = load_image_data(input_path)
    mask, threshold_used = build_mask(
        gray_values,
        threshold,
        invert,
        alpha_channel if keep_alpha else None,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_path)
    alpha_kept = alpha_channel is not None and keep_alpha
    return threshold_used, alpha_kept


def launch_gui() -> None:
    """GUI를 실행하여 이미지를 마스크로 변환합니다."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError as exc:  # pragma: no cover - tkinter이 없을 수 있음
        raise SystemExit("Tkinter 모듈이 필요하지만 사용할 수 없습니다.") from exc

    try:
        from PIL import ImageTk
    except ImportError as exc:  # pragma: no cover - ImageTk가 없을 수 있음
        raise SystemExit("미리보기에는 Pillow의 ImageTk 모듈이 필요합니다.") from exc

    if hasattr(Image, "Resampling"):
        resample_filter = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
    else:  # pragma: no cover - 구버전 Pillow 호환
        resample_filter = getattr(Image, "LANCZOS", Image.BICUBIC)

    bg_primary = "#0f172a"
    bg_panel = "#182447"
    bg_canvas = "#050b1a"
    accent = "#6366f1"
    accent_hover = "#4f46e5"
    neutral_button = "#1f2b4d"
    text_primary = "#e2e8f0"
    text_muted = "#94a3b8"

    root = tk.Tk()
    root.title("이미지 -> 마스크")
    root.configure(bg=bg_primary)
    root.minsize(720, 560)
    root.bind("<Escape>", lambda _event: root.destroy())

    frame = tk.Frame(root, bg=bg_primary, padx=24, pady=22)
    frame.pack(fill="both", expand=True)
    frame.grid_columnconfigure(1, weight=1)

    label_font = ("맑은 고딕", 10)
    entry_font = ("맑은 고딕", 10)
    button_font = ("맑은 고딕", 10, "bold")
    preview_caption_font = ("맑은 고딕", 11, "bold")

    input_var = tk.StringVar()
    output_var = tk.StringVar()
    invert_var = tk.BooleanVar(value=False)
    alpha_var = tk.BooleanVar(value=True)
    status_var = tk.StringVar(value="원본 이미지를 선택하세요.")
    mask_info_var = tk.StringVar(value="자동 임계값: -")

    preview_size = (240, 240)
    preview_images = {"input": None, "mask": None}

    def suggest_output(path_str: str) -> str:
        path = Path(path_str)
        stem = f"{path.stem}_mask.png"
        return str(path.with_name(stem))

    def make_button(parent: tk.Widget, text: str, command, *, accent_style: bool = False) -> tk.Button:
        bg = accent if accent_style else neutral_button
        active_bg = accent_hover if accent_style else "#273861"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=text_primary,
            activebackground=active_bg,
            activeforeground=text_primary,
            bd=0,
            font=button_font,
            padx=14,
            pady=8,
            cursor="hand2",
            relief="flat",
        )

    def style_entry(widget: tk.Entry) -> None:
        widget.configure(
            relief="flat",
            font=entry_font,
            bg="#13203c",
            fg=text_primary,
            insertbackground=text_primary,
            highlightthickness=1,
            highlightbackground="#1f3b64",
            highlightcolor=accent,
            selectbackground="#2563eb",
            selectforeground=text_primary,
        )

    def reset_previews() -> None:
        preview_images["input"] = None
        preview_images["mask"] = None
        input_preview_canvas.delete("all")
        input_preview_canvas.create_text(
            preview_size[0] / 2,
            preview_size[1] / 2,
            text="미리보기 없음",
            fill=text_muted,
            font=("맑은 고딕", 11),
        )
        mask_preview_canvas.delete("all")
        mask_preview_canvas.create_text(
            preview_size[0] / 2,
            preview_size[1] / 2,
            text="미리보기 없음",
            fill=text_muted,
            font=("맑은 고딕", 11),
        )

    def render_to_canvas(image: Image.Image, key: str, canvas: tk.Canvas) -> None:
        display = image.copy()
        display.thumbnail(preview_size, resample_filter)
        preview_images[key] = ImageTk.PhotoImage(display)
        canvas.delete("all")
        canvas.create_image(
            preview_size[0] / 2,
            preview_size[1] / 2,
            image=preview_images[key],
        )

    def update_preview(set_status: bool = True) -> None:
        path_str = input_var.get().strip()
        if not path_str:
            reset_previews()
            mask_info_var.set("자동 임계값: -")
            if set_status:
                status_var.set("원본 이미지를 선택하세요.")
            return

        try:
            input_path = Path(path_str)
            gray_values, alpha_channel = load_image_data(input_path)
            with Image.open(input_path) as src:
                src_image = src.convert("RGBA")
            mask_image, threshold_used = build_mask(
                gray_values,
                None,
                invert_var.get(),
                alpha_channel if alpha_var.get() else None,
            )
        except Exception as exc:  # pragma: no cover - 미리보기 오류 경로
            reset_previews()
            mask_info_var.set("자동 임계값: -")
            status_var.set(f"미리보기 오류: {exc}")
            return

        render_to_canvas(src_image, "input", input_preview_canvas)
        render_to_canvas(mask_image, "mask", mask_preview_canvas)
        mask_info_var.set(f"자동 임계값: {threshold_used}")
        if set_status:
            status_var.set("미리보기가 업데이트되었습니다.")

    def browse_input() -> None:
        path = filedialog.askopenfilename(
            title="원본 이미지 선택",
            filetypes=[
                ("이미지 파일", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp"),
                ("모든 파일", "*.*"),
            ],
        )
        if path:
            input_var.set(path)
            if not output_var.get():
                output_var.set(suggest_output(path))
            status_var.set("옵션을 확인한 뒤 '변환하기'를 눌러주세요.")
            update_preview()

    def browse_output() -> None:
        suggested = output_var.get() or (suggest_output(input_var.get()) if input_var.get() else "mask.png")
        initial_path = Path(suggested)
        path = filedialog.asksaveasfilename(
            title="마스크 저장 위치",
            defaultextension=".png",
            initialdir=str(initial_path.parent),
            initialfile=initial_path.name,
            filetypes=[("PNG 이미지", "*.png"), ("모든 파일", "*.*")],
        )
        if path:
            output_var.set(path)

    def on_option_change() -> None:
        update_preview()

    def do_convert() -> None:
        in_path_str = input_var.get().strip()
        if not in_path_str:
            messagebox.showwarning("입력 필요", "원본 이미지를 선택해주세요.")
            return
        input_path = Path(in_path_str)
        if not input_path.exists():
            messagebox.showerror("잘못된 경로", f"원본 파일을 찾을 수 없습니다:\n{input_path}")
            return

        out_path_str = output_var.get().strip()
        if not out_path_str:
            out_path_str = suggest_output(in_path_str)
            output_var.set(out_path_str)
        output_path = Path(out_path_str)

        try:
            status_var.set("변환 중...")
            root.update_idletasks()
            threshold_used, alpha_kept = convert_to_mask(
                input_path,
                output_path,
                None,
                invert_var.get(),
                alpha_var.get(),
            )
        except Exception as exc:  # pragma: no cover - GUI 오류 경로
            messagebox.showerror("변환 실패", str(exc))
            status_var.set(f"오류: {exc}")
            return

        update_preview(set_status=False)
        extra = " + 알파 유지" if alpha_kept else ""
        message = f"{output_path} 로 저장 완료 (임계값={threshold_used}{extra})"
        status_var.set(message)
        messagebox.showinfo("완료", message)

    # 행 0: 입력 선택 영역
    tk.Label(frame, text="원본 이미지", bg=bg_primary, fg=text_primary, font=label_font).grid(
        row=0, column=0, sticky="w"
    )
    input_entry = tk.Entry(frame, textvariable=input_var, width=48)
    style_entry(input_entry)
    input_entry.grid(row=0, column=1, sticky="ew", padx=(12, 12), pady=(0, 8))
    make_button(frame, "찾기", browse_input).grid(row=0, column=2, sticky="e", pady=(0, 8))

    # 행 1: 출력 선택 영역
    tk.Label(frame, text="출력 마스크", bg=bg_primary, fg=text_primary, font=label_font).grid(
        row=1, column=0, sticky="w"
    )
    output_entry = tk.Entry(frame, textvariable=output_var, width=48)
    style_entry(output_entry)
    output_entry.grid(row=1, column=1, sticky="ew", padx=(12, 12), pady=(0, 12))
    make_button(frame, "찾기", browse_output).grid(row=1, column=2, sticky="e", pady=(0, 12))

    # 행 2: 옵션
    options_row = tk.Frame(frame, bg=bg_primary)
    options_row.grid(row=2, column=0, columnspan=3, sticky="w")
    tk.Checkbutton(
        options_row,
        text="마스크 색상 반전",
        variable=invert_var,
        command=on_option_change,
        bg=bg_primary,
        fg=text_primary,
        selectcolor=bg_panel,
        activebackground=bg_primary,
        activeforeground=text_primary,
        highlightthickness=0,
        font=label_font,
        cursor="hand2",
    ).pack(side="left")
    tk.Checkbutton(
        options_row,
        text="원본 알파 유지",
        variable=alpha_var,
        command=on_option_change,
        bg=bg_primary,
        fg=text_primary,
        selectcolor=bg_panel,
        activebackground=bg_primary,
        activeforeground=text_primary,
        highlightthickness=0,
        font=label_font,
        cursor="hand2",
    ).pack(side="left", padx=(16, 0))

    # 행 3: 미리보기 패널
    preview_frame = tk.Frame(
        frame,
        bg=bg_panel,
        padx=18,
        pady=16,
        highlightbackground="#2f3d5f",
        highlightthickness=1,
        bd=0,
    )
    preview_frame.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(18, 0))
    preview_frame.grid_columnconfigure(0, weight=1)
    preview_frame.grid_columnconfigure(1, weight=1)

    src_preview = tk.Frame(preview_frame, bg=bg_panel)
    src_preview.grid(row=0, column=0, sticky="n", padx=(0, 12))
    tk.Label(src_preview, text="원본", bg=bg_panel, fg=text_primary, font=preview_caption_font).pack(
        anchor="w"
    )
    input_preview_canvas = tk.Canvas(
        src_preview,
        width=preview_size[0],
        height=preview_size[1],
        bg=bg_canvas,
        highlightthickness=0,
    )
    input_preview_canvas.pack(pady=(8, 0))

    mask_preview = tk.Frame(preview_frame, bg=bg_panel)
    mask_preview.grid(row=0, column=1, sticky="n", padx=(12, 0))
    tk.Label(mask_preview, text="마스크", bg=bg_panel, fg=text_primary, font=preview_caption_font).pack(
        anchor="w"
    )
    mask_preview_canvas = tk.Canvas(
        mask_preview,
        width=preview_size[0],
        height=preview_size[1],
        bg=bg_canvas,
        highlightthickness=0,
    )
    mask_preview_canvas.pack(pady=(8, 0))

    tk.Label(
        preview_frame,
        textvariable=mask_info_var,
        bg=bg_panel,
        fg=text_muted,
        font=("맑은 고딕", 10),
        anchor="w",
    ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(16, 0))

    reset_previews()

    # 행 4: 변환 버튼
    make_button(frame, "변환하기", do_convert, accent_style=True).grid(
        row=4, column=2, sticky="e", pady=(18, 0)
    )

    # 행 5: 상태
    tk.Label(
        frame,
        textvariable=status_var,
        bg=bg_primary,
        fg=text_muted,
        anchor="w",
        justify="left",
        wraplength=520,
        font=("맑은 고딕", 10),
    ).grid(row=5, column=0, columnspan=3, sticky="ew", pady=(18, 0))

    input_entry.focus_set()
    root.mainloop()




def main() -> None:
    args = parse_args()

    if args.gui or (args.input is None and args.output is None):
        launch_gui()
        return

    if args.input is None or args.output is None:
        raise SystemExit("GUI를 사용하지 않는 경우 입력과 출력 경로를 모두 지정해야 합니다.")

    threshold_used, alpha_kept = convert_to_mask(
        args.input,
        args.output,
        args.threshold,
        args.invert,
        args.keep_alpha,
    )

    extra = " + 알파 유지" if alpha_kept else ""
    print(f"{args.output} 에 저장 완료 (임계값={threshold_used}{extra})")


if __name__ == "__main__":
    main()
