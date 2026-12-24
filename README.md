<!-- The banner is drawn by art/ in github.com/ZacharySF/ZacharySF. -->
<p align="center">
  <picture><source media="(max-width: 600px)" srcset="docs/assets/banner-phone.svg"><img src="docs/assets/banner.svg" width="100%" alt="ginseng: thousands of futures for one bank balance. Below, a dithered green fan of 2,048 simulated months starts at $600 today, takes a $500 bill on day 17 and spreads wide by day 30, with a dashed line at zero. Three cards sum it up: of 2,048 simulated months 59% go below zero, and starting with $3,900 keeps 95% of them at $1,000 or more."></picture>
</p>

<p align="center">
  When your income changes every month, "can I afford this?" is a hard question.<br>
  Ginseng answers it by living the next month a few thousand times.<br>
  It's a terminal app, and your numbers stay on your computer.
</p>

<p align="center">
  <a href="#run-it"><b>Run it</b></a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#a-look-around">A look around</a> ·
  <a href="#keys-worth-knowing">Keys</a> ·
  <a href="#reference">Reference</a>
</p>

## What it is

An average month tells you nothing if you never have one. Freelance work comes in clumps, rent doesn't, and what matters is whether the two ever miss each other.

Ginseng takes a history of income and spending, shuffles it into thousands of possible months, and shows you how many of them run out of money, when, and by how much. **This is the built-in drought example**, once it's finished:

<img src="docs/images/drought.webp" width="100%" alt="The drought example, finished: 2,048 paths over 30 days, with $3,300 to add in large red digits, 58.7% shortfall odds, a band of cash paths that dips below zero, a histogram of the worst balance on each path, and one red line at the bottom: shortfall likely, 58.7% of paths go below $0, cash lasts 7 days, add $3,300.">

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/ginseng-tui.png" width="100%" alt="The Ginseng home screen in dark green: a wireframe shape floating like a hull over still water, a table of workflows under it, and a portrait drawn in Braille dots down the right side."><br><b>Start here.</b> Six workspaces, and a portrait to keep you company.</td>
    <td width="50%" valign="top"><img src="docs/images/simulate.webp" width="100%" alt="A finished run of the calm example: a sample of its 2,048 paths over 30 days drawn as a rising fan of dots, beside the draws they were made from."><br><b>Run the month.</b> Thousands of paths, with a sample of them drawn when it's done.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/images/atlas.webp" width="100%" alt="The cash-buffer atlas: a table of extra cash, day and the chance of a shortfall, which jumps to 48% on day 8 when nothing is added."><br><b>Ask what would help.</b> Add cash, move the day, and watch the odds change.</td>
    <td width="50%" valign="top"><img src="docs/images/recipe.webp" width="100%" alt="A research recipe open in the editor: settings such as the example, the seed, the horizon and the sampler, one to a line."><br><b>Change the experiment.</b> Every run is a recipe you can edit, rerun and compare.</td>
  </tr>
</table>

<p align="center"><sub>The examples are invented. The portrait was supplied for this interface, and its artist isn't named.</sub></p>

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/ZacharySF/ginseng-tui.git
cd ginseng-tui
uv sync --locked
uv run ginseng-tui
```

Use a terminal font that has Braille characters. You don't need a Nerd Font or image support. `GINSENG_MOTION=0` turns the animation off.

<details>
<summary><b>With portfolio optimization and report plots</b></summary>

```sh
uv sync --locked --extra optimization --extra research
uv run ginseng-tui
```

</details>

<br>

## How it works

**It learns the rhythm.** Good weeks and dry spells come in runs, so it reshuffles your history in blocks of days instead of one day at a time.

**It lives the month.** Each path adds the bills you already know about to one shuffled month. The picture at the top is the built-in drought example: $600 to start, a $500 bill on day 17, and 59% of the months going below zero.

**It tells you the number that matters.** That's how much you'd need to start with so that 95% of the months never dip into your cushion. The drought example keeps a $1,000 cushion, so its answer is $3,900: the $600 it has and $3,300 more.

**It checks itself.** There's a tiny case small enough to work out exactly, by listing every outcome, and the simulation is compared against it. You can also have it keep going until the answer is as precise as you asked for.

More paths make the arithmetic more precise. They don't add any history, so the answer is only as good as the model and the months you gave it.

<br>

## A look around

<table>
  <tr><td><b>Simulation</b></td><td>The forecast itself, on a built-in example or your own JSON</td></tr>
  <tr><td><b>Exact</b></td><td>The tiny example, with every possible outcome listed</td></tr>
  <tr><td><b>Research</b></td><td>Recipes you can edit: compare ways of sampling, stop at a set precision, replay an old run</td></tr>
  <tr><td><b>Risk atlas</b></td><td>How the odds change with more cash or more time</td></tr>
  <tr><td><b>Portfolio</b></td><td>What to sell, and how to split what's left</td></tr>
  <tr><td><b>Archive and notebook</b></td><td>Open an old run, compare it, export it as JSON or CSV</td></tr>
  <tr><td><b>Artwork</b></td><td>The portrait at full size</td></tr>
</table>

Results go under `artifacts/tui/`. The [workspace guide](docs/tui-studio.md) covers recipes, exports and optional connections.

<br>

## Keys worth knowing

| Key | Action |
| --- | --- |
| `Ctrl+P` | Search commands and workflows |
| `Ctrl+R` | Open research |
| `Ctrl+W` | Open artwork |
| `Ctrl+B` | Toggle navigation and inspector |
| `Esc` | Return home |
| `q` | Quit |

<br>

## Reference

This is the terminal part of [Ginseng](https://github.com/nunera/ginseng), pulled out so it can run by itself, with the Python engine behind it. [NOTICE.md](NOTICE.md) records where the code came from. The original has no licence, and this copy doesn't add one.

<details>
<summary><b>What stayed in the full project</b></summary>

The website, HTTP server, database deployment, and native C++ build are maintained in the full Ginseng repository. Connected-service recipes remain available as an optional client for an existing Ginseng server; nothing connects at startup. The native performance suite requires the full repository and reports that requirement when selected. Local simulation, exact enumeration, capture, replay, and diff use NumPy by default.

The `ginseng` Python package and helper CLI are included because research recipes use them. Install this distribution in its own environment if you also develop the full application.

</details>

<details>
<summary><b>Develop</b></summary>

```sh
uv sync --locked --extra optimization --extra research
uv run --no-sync pytest -q
uv build
```

Tests cover numerical behavior, terminal interactions, research subprocesses, compact layouts, and visual snapshots. HTTP server contract tests stay with the full application.

</details>
