
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def rate_bars(ax, table, title):
    rates = table["отмен, %"]
    ax.barh([str(value) for value in table.index], rates, color="#277679")
    ax.invert_yaxis()
    ax.set(title=title, xlabel="Доля отмен", xlim=(0, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def finish(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)
