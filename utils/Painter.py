import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


class Painter:
    cmap = "inferno"

    @staticmethod
    def plot_solution(data, ax = None, title = None, vmin = None, vmax = None, cmap = None,
                        has_axis = True, has_colorbar = False, cbar_label = "Temp"):
        if ax is None:
            _, ax = plt.subplots(figsize = (6, 5))

        im = ax.imshow(data, cmap = cmap or Painter.cmap, origin = "lower",
                        extent = [0, 1, 0, 1], vmin = vmin, vmax = vmax)
        if title is not None:
            ax.set_title(title)

        if has_axis:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
        else:
            ax.set_xticks([])
            ax.set_yticks([])

        if has_colorbar:
            ax.figure.colorbar(im, ax = ax, label = cbar_label)
        return im

class Panel:
    def __init__(self, data, cmap = None, vmin = 0.0, vmax = 1.0, text = None):
        self.data = np.asarray(data)
        self.cmap = cmap
        self.vmin = vmin
        self.vmax = vmax
        self.text = text
        self.im = None

    def frame(self, k):
        if (self.data.ndim == 2):
            return self.data
        else:
            return self.data[k]

    def draw(self, ax, k = 0):
        self.im = Painter.plot_solution(self.frame(k), ax = ax, cmap = self.cmap,
                                        vmin = self.vmin, vmax = self.vmax, has_axis = False)
        
        if self.text is not None:
            ax.text(0.05, 0.05, self.text, transform = ax.transAxes, color = "white", fontsize = 7,
                    bbox = dict(facecolor = "black", alpha = 0.55, pad = 1.0, edgecolor = "none"))

    def update(self, k):
        self.im.set_data(self.frame(k))
        
        
    
class Grid:
    def __init__(self, num_rows, num_cols,
                 row_labels, col_labels, color_bar_label,title = None):
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.row_labels = row_labels
        self.col_labels = col_labels
        self.title = title
        self.color_bar_label = color_bar_label
        
        self.panels = []
        
        for i in range(self.num_rows):
            self.panels.append([])
            for j in range(self.num_cols):
                self.panels[i].append([])
    
    def set_panel(self, in_row, in_col, in_panel):
        self.panels[in_row][in_col] = in_panel
    
    
    def build(self, n_instant = 0, padding = 0.9):
        fig, axes = plt.subplots(self.num_rows, self.num_cols, squeeze = False,
                                 figsize = (1.6 * self.num_cols + 1.2, 1.6 * self.num_rows + padding),
                                 gridspec_kw = {"wspace": 0.06, "hspace": 0.06})
        
        for i in range(self.num_rows):
            for j in range(self.num_cols):
                self.panels[i][j].draw(axes[i, j], n_instant)
                
                if i == 0 and self.col_labels is not None:
                    axes[i, j].set_title(self.col_labels[j], fontsize = 10)
                if j == 0 and self.row_labels is not None:
                    axes[i, j].set_ylabel(self.row_labels[i], fontsize = 11)
        
        fig.colorbar(self.panels[-1][-1].im, ax = axes,
                     fraction = 0.02, pad = 0.015,
                     label = self.color_bar_label)
        
        if self.title is not None:
            self.suptitle = fig.suptitle(self.title, fontsize = 12)
        return fig
        
        
    def save(self, path, n_instant = 0, dpi = 300):
        fig = self.build(n_instant)
        fig.savefig(f"{path}.png", dpi = dpi, bbox_inches = "tight")
        plt.close(fig)
        
class PairedGrid:
    def __init__(self, num_rows, num_models, row_labels, model_labels, fig_width = 7.2):
        self.num_rows = num_rows
        self.num_models = num_models
        self.row_labels = row_labels
        self.model_labels = model_labels
        self.fig_width = fig_width
        
        self.reference = [None] * num_rows
        self.solutions = [[None] * num_models for _ in range(num_rows)]
        self.errors = [[None] * num_models for _ in range(num_rows)]
    
    def set_reference(self, in_row, in_panel):
        self.reference[in_row] = in_panel
    
    def set_pair(self, in_row, in_model, in_solution, in_error):
        self.solutions[in_row][in_model] = in_solution
        self.errors[in_row][in_model] = in_error
    
    
    def build(self):
        m = self.num_models
        ratios = [1.0] + [0.28, 1.0, 0.07, 1.0] * m
        panel = self.fig_width * 0.90 / sum(ratios)
        
        fig, axes = plt.subplots(self.num_rows, 1 + 4 * m, squeeze = False,
                                 figsize = (self.fig_width, panel * self.num_rows + 0.55),
                                 gridspec_kw = {"width_ratios": ratios})
        
        for r in range(self.num_rows):
            self.reference[r].draw(axes[r][0])
            axes[r][0].set_ylabel(self.row_labels[r], fontsize = 7)
            
            for i in range(m):
                axes[r][1 + 4 * i].axis("off")
                axes[r][3 + 4 * i].axis("off")
                self.solutions[r][i].draw(axes[r][2 + 4 * i])
                self.errors[r][i].draw(axes[r][4 + 4 * i])
        
        axes[0][0].set_title("Referencia", fontsize = 7)
        for i in range(m):
            axes[0][2 + 4 * i].set_title("Solución", fontsize = 6)
            axes[0][4 + 4 * i].set_title("Error", fontsize = 6)
        
        fig.tight_layout(pad = 0.2, w_pad = 0.15, h_pad = 0.3, rect = (0, 0, 0.935, 0.88))
        
        for i in range(m):
            x0 = axes[0][2 + 4 * i].get_position().x0
            x1 = axes[0][4 + 4 * i].get_position().x1
            fig.text((x0 + x1) / 2, 0.99, self.model_labels[i], ha = "center", va = "top", fontsize = 8, fontweight = "bold")
        
        cax = fig.add_axes([0.945, 0.12, 0.010, 0.62])
        cbar = fig.colorbar(self.errors[-1][-1].im, cax = cax, extend = "max")
        cbar.ax.tick_params(labelsize = 6.5)
        return fig
    
    
    def save(self, path, dpi = 300):
        fig = self.build()
        fig.savefig(f"{path}.png", dpi = dpi, bbox_inches = "tight", pad_inches = 0.03)
        plt.close(fig)
        
class Animator:
    def __init__(self, in_grid, in_time_labels, hold = 15, fps = 12):
        self.grid = in_grid
        self.time_labels = in_time_labels
        self.hold = hold
        self.fps = fps

    def save(self, path, dpi = 130):
        n_t = len(self.time_labels)
        self.grid.title = self.time_labels[0]
        fig = self.grid.build(n_instant = 0, padding = 1.1)

        def update(f):
            k = min(f, n_t - 1)
            for row in self.grid.panels:
                for panel in row:
                    panel.update(k)
            self.grid.suptitle.set_text(self.time_labels[k])
            return []

        anim = FuncAnimation(fig, update, frames = n_t + self.hold, blit = False)
        anim.save(f"{path}.gif", writer = PillowWriter(fps = self.fps), dpi = dpi)
        plt.close(fig)