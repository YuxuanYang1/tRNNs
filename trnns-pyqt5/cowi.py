# cowi.py
import sys
import traceback
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit,
    QCheckBox, QMessageBox, QTextEdit, QLabel, QComboBox,
    QListWidgetItem, QListWidget, QFileDialog
)
from PyQt5.QtCore import Qt


def app_dir():
    """exe 所在目录（打包后）或脚本所在目录（开发时）"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


class CoanPlotWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("损失对比绘图工具")
        self.setMinimumSize(900, 760)
        self.setAcceptDrops(True)

        self.items = []
        self.last_out = None

        main_layout = QVBoxLayout()

        # ---------- 参数表单 ----------
        form = QFormLayout()

        self.fig_width = QDoubleSpinBox(); self.fig_width.setRange(2, 20); self.fig_width.setSingleStep(0.5); self.fig_width.setValue(8)
        form.addRow("图宽度(inch):", self.fig_width)

        self.fig_height = QDoubleSpinBox(); self.fig_height.setRange(2, 15); self.fig_height.setSingleStep(0.5); self.fig_height.setValue(5)
        form.addRow("图高度(inch):", self.fig_height)

        self.dpi_sp = QSpinBox(); self.dpi_sp.setRange(50, 400); self.dpi_sp.setValue(150)
        form.addRow("DPI:", self.dpi_sp)

        self.title_edit = QLineEdit("训练损失收敛对比")
        form.addRow("图表标题:", self.title_edit)

        self.xlabel_edit = QLineEdit("epoch")
        form.addRow("X轴标签:", self.xlabel_edit)

        self.ylabel_edit = QLineEdit("loss")
        form.addRow("Y轴标签:", self.ylabel_edit)

        self.title_fs = QSpinBox(); self.title_fs.setRange(6, 30); self.title_fs.setValue(14)
        form.addRow("标题字号:", self.title_fs)

        self.label_fs = QSpinBox(); self.label_fs.setRange(6, 24); self.label_fs.setValue(11)
        form.addRow("轴标签字号:", self.label_fs)

        self.legend_fs = QSpinBox(); self.legend_fs.setRange(6, 24); self.legend_fs.setValue(10)
        form.addRow("图例字号:", self.legend_fs)

        self.line_w = QDoubleSpinBox(); self.line_w.setRange(0.5, 5); self.line_w.setSingleStep(0.5); self.line_w.setValue(1.5)
        form.addRow("线宽:", self.line_w)

        self.legend_loc = QComboBox()
        self.legend_loc.addItems(["best", "upper right", "upper left", "lower right", "lower left",
                                  "center right", "center left", "upper center", "lower center"])
        form.addRow("图例位置:", self.legend_loc)

        self.grid_chk = QCheckBox(); self.grid_chk.setChecked(True)
        form.addRow("显示网格:", self.grid_chk)

        self.legend_chk = QCheckBox(); self.legend_chk.setChecked(True)
        form.addRow("显示图例:", self.legend_chk)

        # 坐标轴范围（留空 = 自动）
        range_row = QHBoxLayout()
        self.xmin_edit = QLineEdit(); self.xmin_edit.setPlaceholderText("自动"); self.xmin_edit.setMaximumWidth(60)
        self.xmax_edit = QLineEdit(); self.xmax_edit.setPlaceholderText("自动"); self.xmax_edit.setMaximumWidth(60)
        self.ymin_edit = QLineEdit(); self.ymin_edit.setPlaceholderText("自动"); self.ymin_edit.setMaximumWidth(60)
        self.ymax_edit = QLineEdit(); self.ymax_edit.setPlaceholderText("自动"); self.ymax_edit.setMaximumWidth(60)
        range_row.addWidget(QLabel("X:")); range_row.addWidget(self.xmin_edit)
        range_row.addWidget(QLabel("~")); range_row.addWidget(self.xmax_edit)
        range_row.addSpacing(15)
        range_row.addWidget(QLabel("Y:")); range_row.addWidget(self.ymin_edit)
        range_row.addWidget(QLabel("~")); range_row.addWidget(self.ymax_edit)
        range_row.addStretch()
        form.addRow("坐标轴范围:", range_row)

        main_layout.addLayout(form)

        # ---------- 输出路径 ----------
        out_row = QHBoxLayout()
        self.out_edit = QLineEdit(os.path.join(app_dir(), "loss_plot.png"))
        self.out_btn = QPushButton("另存为...")
        self.out_btn.clicked.connect(self.choose_output)
        out_row.addWidget(QLabel("输出图片:"))
        out_row.addWidget(self.out_edit)
        out_row.addWidget(self.out_btn)
        main_layout.addLayout(out_row)

        self.auto_open_chk = QCheckBox("保存后自动打开图片"); self.auto_open_chk.setChecked(True)
        main_layout.addWidget(self.auto_open_chk)

        # ---------- 拖拽提示 ----------
        tip = QLabel("把 history.npz 文件直接拖进来，可一次拖多个")
        tip.setAlignment(Qt.AlignCenter)
        tip.setStyleSheet("color:#2266bb; padding:4px;")
        main_layout.addWidget(tip)

        # ---------- 文件列表 ----------
        self.file_text = QTextEdit()
        self.file_text.setReadOnly(True)
        self.file_text.setPlaceholderText("拖拽进来的 npz 文件会显示在这里...")
        self.file_text.setMaximumHeight(100)
        main_layout.addWidget(QLabel("已选择文件："))
        main_layout.addWidget(self.file_text)

        # ---------- 图例标签修改 ----------
        self.label_list = QListWidget()
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("选中条目，在这里修改图例名称")
        self.apply_label_btn = QPushButton("更新图例标签")

        label_row = QHBoxLayout()
        label_row.addWidget(self.label_edit)
        label_row.addWidget(self.apply_label_btn)

        main_layout.addWidget(QLabel("图例标签列表（可选中修改）："))
        main_layout.addWidget(self.label_list)
        main_layout.addLayout(label_row)

        self.label_list.currentRowChanged.connect(self.on_select_item)
        self.apply_label_btn.clicked.connect(self.on_apply_label)
        self.label_edit.returnPressed.connect(self.on_apply_label)

        # ---------- 按钮 ----------
        btn_row = QHBoxLayout()
        self.clear_btn = QPushButton("清空列表")
        self.clear_btn.clicked.connect(self.clear_list)
        self.plot_btn = QPushButton("执行绘图并保存图片")
        self.plot_btn.clicked.connect(self.do_plot)
        self.open_btn = QPushButton("打开上次的图片")
        self.open_btn.clicked.connect(self.open_last_image)
        btn_row.addStretch()
        btn_row.addWidget(self.clear_btn)
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.plot_btn)
        btn_row.addStretch()
        main_layout.addLayout(btn_row)

        main_layout.addStretch()
        self.setLayout(main_layout)

    # ---------- 拖拽 ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        added = 0
        for url in e.mimeData().urls():
            if not url.isLocalFile():
                continue
            p = url.toLocalFile()
            if os.path.isfile(p) and p.lower().endswith(".npz"):
                if any(it["path"] == p for it in self.items):
                    continue
                # 默认用上一级目录名当标签，比如 Round3
                default_label = os.path.basename(os.path.dirname(p)) or os.path.basename(p)
                self.items.append({"path": p, "label": default_label})
                added += 1

        self.refresh_files()
        if added:
            QMessageBox.information(self, "完成", f"添加了 {added} 个 npz 文件")
        else:
            QMessageBox.warning(self, "提示", "没有新增文件（可能重复或不是 .npz）")
        e.acceptProposedAction()

    def refresh_files(self):
        self.sync_label_list()
        if not self.items:
            self.file_text.setPlainText("")
            return
        lines = []
        for i, it in enumerate(self.items):
            lines.append(f"[{i+1}] label:{it['label']}  ->  {it['path']}")
        self.file_text.setPlainText("\n".join(lines))

    def sync_label_list(self):
        self.label_list.clear()
        for it in self.items:
            QListWidgetItem(it["label"], self.label_list)

    def clear_list(self):
        self.items.clear()
        self.label_list.clear()
        self.label_edit.clear()
        self.refresh_files()

    def on_select_item(self, row):
        if 0 <= row < len(self.items):
            self.label_edit.setText(self.items[row]["label"])

    def on_apply_label(self):
        row = self.label_list.currentRow()
        if 0 <= row < len(self.items):
            new_name = self.label_edit.text().strip()
            if new_name:
                self.items[row]["label"] = new_name
                self.sync_label_list()
                self.label_list.setCurrentRow(row)
                self.refresh_files()
        else:
            QMessageBox.warning(self, "提示", "请先在列表里选中一条")

    # ---------- 工具 ----------
    @staticmethod
    def _parse_range(text):
        text = text.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def choose_output(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存图片", self.out_edit.text(), "PNG 图片 (*.png);;所有文件 (*.*)")
        if path:
            self.out_edit.setText(path)

    def open_last_image(self):
        p = self.last_out or self.out_edit.text().strip()
        if p and os.path.isfile(p):
            self._open_file(p)
        else:
            QMessageBox.warning(self, "提示", "还没有生成图片")

    @staticmethod
    def _open_file(path):
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # noqa
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # ---------- 绘图（只导出图片） ----------
    def do_plot(self):
        if not self.items:
            QMessageBox.warning(self, "提示", "请先拖拽 history.npz 文件")
            return

        try:
            self._plot_and_save()
        except Exception:
            QMessageBox.critical(self, "绘图失败", traceback.format_exc())

    def _plot_and_save(self):
        w = self.fig_width.value()
        h = self.fig_height.value()
        dpi = self.dpi_sp.value()
        title = self.title_edit.text()
        xlab = self.xlabel_edit.text()
        ylab = self.ylabel_edit.text()
        tfs = self.title_fs.value()
        lfs = self.label_fs.value()
        efs = self.legend_fs.value()
        lw = self.line_w.value()
        loc = self.legend_loc.currentText()
        show_grid = self.grid_chk.isChecked()
        show_legend = self.legend_chk.isChecked()

        fig = Figure(figsize=(w, h), dpi=dpi)
        ax = fig.add_subplot(111)

        ok = 0
        failed = []
        for item in self.items:
            fp = item["path"]
            try:
                with np.load(fp, allow_pickle=True) as data:
                    if "epochs" in data.files and "losses" in data.files:
                        xs = np.asarray(data["epochs"], dtype=float).ravel()
                        ys = np.asarray(data["losses"], dtype=float).ravel()
                    elif "losses" in data.files:
                        ys = np.asarray(data["losses"], dtype=float).ravel()
                        xs = np.arange(len(ys), dtype=float)
                    else:
                        failed.append(f"{os.path.basename(fp)}: 没有 epochs/losses")
                        continue

                n = min(len(xs), len(ys))
                if n == 0:
                    failed.append(f"{os.path.basename(fp)}: 数据为空")
                    continue
                ax.plot(xs[:n], ys[:n], label=item["label"], linewidth=lw)
                ok += 1
            except Exception as ex:
                failed.append(f"{os.path.basename(fp)}: {ex}")

        if ok == 0:
            msg = "没有成功加载任何曲线\n\n" + "\n".join(failed)
            QMessageBox.warning(self, "无有效数据", msg)
            return

        ax.set_title(title, fontsize=tfs)
        ax.set_xlabel(xlab, fontsize=lfs)
        ax.set_ylabel(ylab, fontsize=lfs)
        if show_grid:
            ax.grid(alpha=0.3)
        if show_legend:
            ax.legend(loc=loc, fontsize=efs)
        ax.tick_params(labelsize=lfs)

        xmin = self._parse_range(self.xmin_edit.text())
        xmax = self._parse_range(self.xmax_edit.text())
        ymin = self._parse_range(self.ymin_edit.text())
        ymax = self._parse_range(self.ymax_edit.text())
        if xmin is not None or xmax is not None:
            ax.set_xlim(xmin, xmax)
        if ymin is not None or ymax is not None:
            ax.set_ylim(ymin, ymax)

        ax.relim()
        ax.autoscale_view()

        out_path = self.out_edit.text().strip() or os.path.join(app_dir(), "loss_plot.png")
        if not os.path.splitext(out_path)[1]:
            out_path += ".png"
        d = os.path.dirname(out_path)
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)

        try:
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        except PermissionError:
            QMessageBox.critical(self, "保存失败", f"文件被占用，无法写入：\n{out_path}\n请先关闭正在查看这张图片的程序。")
            return

        # 及时释放，避免连续绘图内存堆积（Win7 + 32 位 Python 时尤其重要）
        fig.clear()
        del fig

        self.last_out = out_path

        note = ""
        if failed:
            note = "\n\n以下文件被跳过：\n" + "\n".join(failed)

        if self.auto_open_chk.isChecked():
            self._open_file(out_path)

        QMessageBox.information(self, "绘图完成", f"已保存到：\n{out_path}{note}")
