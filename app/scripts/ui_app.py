from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from .ui_backend import BatchSettings, DEFAULT_CHANNEL_INDEX, ImportJob, run_batch, scan_source
except ImportError:
    from ui_backend import BatchSettings, DEFAULT_CHANNEL_INDEX, ImportJob, run_batch, scan_source


class FluorescenceApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("四色荧光批量分析")
        self.geometry("1180x820")
        self.minsize(1000, 700)
        self.jobs: list[ImportJob] = []
        self.last_output: Path | None = None
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._build_style()
        self._build_ui()
        self.after(100, self._drain_events)

    def _build_style(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"))
        style.configure("Hint.TLabel", foreground="#555555")
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)
        ttk.Label(root, text="四色荧光批量分析", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            root,
            text="导入独立 TIFF 或 Leica LIF，自动识别通道，使用已验证参数完成分割、统计、QC 与溯源。",
            style="Hint.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        paths = ttk.LabelFrame(root, text="1. 文件与输出", padding=10)
        paths.pack(fill="x")
        self.source_var = tk.StringVar()
        self.mask_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str((Path.cwd() / "ui_runs").resolve()))
        self._path_row(paths, 0, "输入文件/文件夹", self.source_var, self._browse_source)
        self._path_row(paths, 1, "现有 mask 文件夹（可选）", self.mask_var, self._browse_masks)
        self._path_row(paths, 2, "输出根目录", self.output_var, self._browse_output)

        settings = ttk.Frame(root)
        settings.pack(fill="x", pady=10)
        mapping = ttk.LabelFrame(settings, text="2. 通道映射", padding=10)
        mapping.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.channel_vars: dict[str, tk.StringVar] = {}
        for row, (channel, label) in enumerate(
            [("DAPI", "DAPI / 蓝"), ("RFP", "RFP / 红"), ("INS_SST", "INS·SST / 绿"), ("GCG", "GCG / 白")]
        ):
            ttk.Label(mapping, text=label).grid(row=row, column=0, sticky="w", pady=3)
            variable = tk.StringVar(value=str(DEFAULT_CHANNEL_INDEX[channel]))
            self.channel_vars[channel] = variable
            ttk.Combobox(mapping, textvariable=variable, values=("0", "1", "2", "3", "4", "5"), width=7, state="readonly").grid(
                row=row, column=1, sticky="w", padx=8
            )
        ttk.Label(mapping, text="LIF/ch00 命名默认：0=DAPI，1=GCG，2=RFP，3=INS·SST", style="Hint.TLabel").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

        params = ttk.LabelFrame(settings, text="3. 已验证参数", padding=10)
        params.pack(side="left", fill="both", expand=True, padx=(5, 0))
        self.param_vars = {
            "pixel": tk.StringVar(value="0.649365234"),
            "diameter": tk.StringVar(value="6"),
            "cellprob": tk.StringVar(value="-4"),
            "flow": tk.StringVar(value="1.2"),
            "min_size": tk.StringVar(value="3"),
            "expand": tk.StringVar(value="3"),
            "rfp": tk.StringVar(value="260"),
            "ins": tk.StringVar(value="140"),
            "gcg": tk.StringVar(value="460"),
        }
        fields = [
            ("像素尺寸 µm/px", "pixel"),
            ("核直径 px", "diameter"),
            ("cellprob", "cellprob"),
            ("flow", "flow"),
            ("min size", "min_size"),
            ("外扩 µm", "expand"),
            ("RFP 阈值", "rfp"),
            ("INS·SST 阈值", "ins"),
            ("GCG 阈值", "gcg"),
        ]
        for index, (label, key) in enumerate(fields):
            row, column = divmod(index, 3)
            ttk.Label(params, text=label).grid(row=row * 2, column=column, sticky="w", padx=(0, 8))
            ttk.Entry(params, textvariable=self.param_vars[key], width=13).grid(row=row * 2 + 1, column=column, sticky="w", padx=(0, 12), pady=(1, 7))

        options = ttk.Frame(params)
        options.grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.gpu_var = tk.BooleanVar(value=True)
        self.generate_var = tk.BooleanVar(value=True)
        self.border_var = tk.BooleanVar(value=True)
        self.hash_var = tk.BooleanVar(value=True)
        self.override_var = tk.BooleanVar(value=True)
        for text, variable in [
            ("GPU 分割", self.gpu_var),
            ("缺失 mask 自动生成", self.generate_var),
            ("排除触边细胞", self.border_var),
            ("计算 SHA256", self.hash_var),
            ("y7 Series005 定向参数", self.override_var),
        ]:
            ttk.Checkbutton(options, text=text, variable=variable).pack(side="left", padx=(0, 10))

        jobs_frame = ttk.LabelFrame(root, text="4. 批量任务", padding=8)
        jobs_frame.pack(fill="both", expand=True)
        columns = ("image_id", "source", "channels", "mask", "status")
        self.tree = ttk.Treeview(jobs_frame, columns=columns, show="headings", height=10)
        for column, label, width in [
            ("image_id", "图像 ID", 230),
            ("source", "来源", 190),
            ("channels", "通道", 210),
            ("mask", "Mask", 110),
            ("status", "状态", 260),
        ]:
            self.tree.heading(column, text=label)
            self.tree.column(column, width=width, anchor="w")
        scrollbar = ttk.Scrollbar(jobs_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        actions = ttk.Frame(root)
        actions.pack(fill="x", pady=(10, 6))
        self.scan_button = ttk.Button(actions, text="扫描并识别通道", command=self.scan)
        self.scan_button.pack(side="left")
        self.run_button = ttk.Button(actions, text="开始批量处理", style="Accent.TButton", command=self.start_run)
        self.run_button.pack(side="left", padx=8)
        ttk.Button(actions, text="打开输出目录", command=self.open_output).pack(side="left")
        self.progress = ttk.Progressbar(actions, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=(16, 0))

        log_frame = ttk.LabelFrame(root, text="运行信息", padding=6)
        log_frame.pack(fill="x")
        self.log_text = tk.Text(log_frame, height=8, wrap="word", font=("Consolas", 9), state="disabled")
        self.log_text.pack(fill="x")

    def _path_row(self, parent, row: int, label: str, variable: tk.StringVar, command) -> None:
        ttk.Label(parent, text=label, width=24).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=6)
        ttk.Button(parent, text="浏览…", command=command).grid(row=row, column=2)
        parent.columnconfigure(1, weight=1)

    def _browse_source(self) -> None:
        path = filedialog.askopenfilename(title="选择 Leica LIF（取消后可选文件夹）", filetypes=[("Leica LIF", "*.lif"), ("所有文件", "*.*")])
        if not path:
            path = filedialog.askdirectory(title="选择独立 TIFF 文件夹")
        if path:
            self.source_var.set(path)

    def _browse_masks(self) -> None:
        path = filedialog.askdirectory(title="选择现有 mask 文件夹")
        if path:
            self.mask_var.set(path)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="选择输出根目录")
        if path:
            self.output_var.set(path)

    def _channel_indices(self) -> dict[str, int]:
        values = {name: int(variable.get()) for name, variable in self.channel_vars.items()}
        if len(set(values.values())) != len(values):
            raise ValueError("四个通道不能映射到同一个通道编号。")
        return values

    def scan(self) -> None:
        try:
            source = Path(self.source_var.get().strip())
            if not source.exists():
                raise ValueError("请选择有效输入文件或文件夹。")
            mask_dir = Path(self.mask_var.get().strip()) if self.mask_var.get().strip() else None
            self.jobs = scan_source(source, mask_dir, self._channel_indices())
            self._refresh_jobs()
            ready = sum(job.status == "ready" for job in self.jobs)
            self._log(f"扫描完成：{len(self.jobs)} 个任务，{ready} 个四通道完整。")
            if not self.jobs:
                messagebox.showwarning("未识别数据", "未找到可识别的四通道 TIFF 或 LIF 图像。")
        except Exception as exc:
            messagebox.showerror("扫描失败", str(exc))

    def _refresh_jobs(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for job in self.jobs:
            channel_text = ", ".join(name for name in ("DAPI", "RFP", "INS_SST", "GCG") if name in job.channels)
            if job.source_kind.startswith("raw_lif"):
                channel_text = "LIF: 4 个映射通道"
            self.tree.insert(
                "",
                "end",
                values=(
                    job.image_id,
                    job.lif_name or Path(job.source_path).name,
                    channel_text,
                    "已有" if job.mask_path else "待生成",
                    "可运行" if job.status == "ready" else job.message,
                ),
            )

    def _settings(self) -> BatchSettings:
        return BatchSettings(
            source_path=self.source_var.get().strip(),
            mask_dir=self.mask_var.get().strip(),
            output_root=self.output_var.get().strip(),
            pixel_size_um=float(self.param_vars["pixel"].get()),
            diameter_px=float(self.param_vars["diameter"].get()),
            cellprob_threshold=float(self.param_vars["cellprob"].get()),
            flow_threshold=float(self.param_vars["flow"].get()),
            min_size_px=int(self.param_vars["min_size"].get()),
            expand_distance_um=float(self.param_vars["expand"].get()),
            rfp_threshold=float(self.param_vars["rfp"].get()),
            ins_sst_threshold=float(self.param_vars["ins"].get()),
            gcg_threshold=float(self.param_vars["gcg"].get()),
            exclude_border_cells=self.border_var.get(),
            generate_missing_masks=self.generate_var.get(),
            use_gpu=self.gpu_var.get(),
            apply_y7_series005_override=self.override_var.get(),
            hash_inputs=self.hash_var.get(),
            channel_indices=self._channel_indices(),
        )

    def start_run(self) -> None:
        if not self.jobs:
            self.scan()
        if not self.jobs:
            return
        try:
            settings = self._settings()
            if settings.pixel_size_um <= 0 or settings.expand_distance_um < 0:
                raise ValueError("像素尺寸必须大于 0，外扩距离不能小于 0。")
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        self.scan_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.progress.configure(value=0, maximum=max(1, len(self.jobs)))
        threading.Thread(target=self._run_worker, args=(settings,), daemon=True).start()

    def _run_worker(self, settings: BatchSettings) -> None:
        try:
            output = run_batch(
                settings,
                self.jobs,
                log=lambda message: self.events.put(("log", message)),
                progress=lambda current, total: self.events.put(("progress", (current, total))),
            )
            self.events.put(("done", output))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self._log(str(payload))
                elif kind == "progress":
                    current, total = payload
                    self.progress.configure(maximum=max(1, total), value=current)
                elif kind == "done":
                    self.last_output = Path(payload)
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    self.progress.configure(value=self.progress["maximum"])
                    messagebox.showinfo("处理完成", f"结果已保存：\n{self.last_output}")
                elif kind == "error":
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    self._log(str(payload))
                    messagebox.showerror("处理失败", str(payload))
        except queue.Empty:
            pass
        self.after(100, self._drain_events)

    def _log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def open_output(self) -> None:
        path = self.last_output or Path(self.output_var.get().strip())
        if path and Path(path).exists():
            os.startfile(str(path))
        else:
            messagebox.showwarning("目录不存在", "尚未生成输出目录。")


def main() -> int:
    app = FluorescenceApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

