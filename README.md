REINVENT 4
==========


Description
-----------

REINVENT is a molecular design tool for de novo design, scaffold hopping,
R-group replacement, linker design, molecule optimization, and other small
molecule design tasks.  REINVENT uses a Reinforcement Learning
(RL) algorithm to generate optimized molecules compliant with a user defined
property profile defined as a multi-component score.  Transfer Learning (TL)
can be used to create or pre-train a model that generates molecules closer
to a set of input molecules. 

A paper describing the software has been published as Open Access in the
Journal of Cheminformatics:
[Reinvent 4: Modern AI–driven generative molecule design](https://link.springer.com/article/10.1186/s13321-024-00812-5?utm_source=rct_congratemailt&utm_medium=email&utm_campaign=oa_20240221&utm_content=10.1186/s13321-024-00812-5).
See AUTHORS.md for references to previous papers.


Requirements
------------

REINVENT is being developed on Linux and supports both GPU and CPU.  The Linux
version is fully validated.  REINVENT on Windows and MacOSX support GPU and CPU,
but Windows is less well tested and therefore support limited.

The code is written in Python 3 (>= 3.11).  The list of
dependencies can be found in the repository (see also Installation below).

A GPU is not strictly necessary but strongly recommended for performance
reasons especially for transfer learning and model training.  For Reinforcement
learning (RL) a GPU is less important because most scoring components run on
the CPU.

Note that if no GPU is installed in your computer the code will run on the
CPU automatically.  REINVENT [supports](https://pytorch.org/get-started/locally/), as of this writing, NVIDIA GPUs,
some AMD GPUs, Intel ARC, and newer Apple GPUs.  For many design tasks a memory
of about 8 GiB for both CPU main memory and GPU memory is sufficient.


Installation
------------

**Using conda**

1. Clone this Git repository. Add `--depth 1` for only the newest version as the repository has grown quite large over time.
    ```shell
    git clone git@github.com:MolecularAI/REINVENT4.git  # --depth 1
    ```
1. Create a Python environment and install a compatible version of Python, for example with [Conda](https://conda.io/projects/conda/en/latest/index.html) or other virtual environments.
    ```shell
    conda create --name reinvent4 python=3.11
    conda activate reinvent4
    ```
1. Change directory to the repository to install.  You will need to set the right processor type, see [PyTorch versions](https://pytorch.org/get-started/locally/). Make sure that the toolkit version (e.g. CUDA) is compatible with the hardware driver (e.g. NVIDIA) of your OS.  Linux supports CUDA (e.g. "cu126"), AMD ROCm (e.g. "rocm6.4"), Intel XPU ("xpu") and CPU. Windows supports CUDA, XPU and CPU.  Newer Apple chips e.g. M5 are supported by PyTorch's MPS backend (use "mac" as processor type). Optionally, you can select dependencies "openeye" (for ROCS; you need to obtain your own license), "chemprop1" for Chemprop v1, "isim" for similarity tracking in TensorBoard, "bitbirch" for the BitBirch diversity filter and IS-weighted inception (requires `bblean`), or "none" to skip all.  The default is installation of "all" dependencies.  See the help text from the install script for details.
    ```shell
    python install.py --help

    # install all packages including chemprop2 for e.g. CUDA 12.6
    # make sure the CUDA version is compatible with the NVIDIA driver
    python install.py cu126  # or rocm6.4, xpu, mac, cpu, etc.

    # if you still want Chemprop v1 (but check https://chemprop.readthedocs.io/en/main/convert_v1_to_v2.html)
    # python install.py -e cu126 -d all chemprop1  # install all packages with Chemprop v1
 
    ```
1. Test the tool. The installer has added a script `reinvent` to your PATH.
    ```shell
    reinvent --help
    ```

**Using uv (experimental)**

[uv](https://docs.astral.sh/uv/) is a fast Python package manager that handles virtual environments and dependencies in one step.

1. Clone this Git repository. Add `--depth 1` for only the newest version as the repository has grown quite large over time.
    ```shell
    git clone git@github.com:MolecularAI/REINVENT4.git  # --depth 1
    ```
1. Change directory to the repository and run `uv sync`.  The PyTorch index for CUDA 12.6 is pre-configured in `pyproject.toml`.
    ```shell
    cd REINVENT4
    uv sync                   # core dependencies
    uv sync --extra isim      # + iSIM similarity tracking in TensorBoard
    uv sync --extra bitbirch  # + BitBirch diversity filter and IS-weighted inception
    uv sync --extra all       # + OpenEye ROCS (requires a license)
    ```
1. Test the tool.
    ```shell
    uv run reinvent --help


Prior models
------------

All public prior models can be found on [Zenodo](https://doi.org/10.5281/zenodo.15641296).


Basic Usage
-----------

REINVENT is a command line tool and works principally as follows
```shell
reinvent -l sampling.log sampling.toml
```

This writes logging information to the file `sampling.log`.  If you wish to write
this to the screen, leave out the `-l sampling.log` part. `sampling.toml` is the
configuration file.  The main format is [TOML](https://toml.io/en/) as it tends to be more user friendly.  JSON and YAML are supported too.

Sample TOML configuration files for all run modes are located in `configs/` in
the repository.  File paths in these files need to be adjusted to your local
installation.  You will need to choose a model and the appropriate run mode
depending on the research problem you are trying to address.  There is
additional documentation in `configs/` in several `*.md` files with
instructions on how to configure the TOML file.  Internal priors can be
referenced with a dot notation (see `reinvent/prior_registry.py`).


CLI Reference
-------------

Run `reinvent --help` for a full list of options.

| Flag | Description | Default |
|------|-------------|---------|
| `FILE` | Input configuration file (positional) | — |
| `-f`, `--config-format` | Force config file format: toml, json, yaml | toml |
| `-d`, `--device` | Torch device: cuda, cpu. Overwrites config file setting | — |
| `-l`, `--log-filename` | Write log to file instead of stderr | stderr |
| `--log-level` | Log verbosity level (see below) | info |
| `-s`, `--seed` | Random seed for reproducibility | — |
| `--dotenv-filename` | Dotenv file for scoring component environment setup | — |
| `--enable-rdkit-log-levels` | Enable RDKit log levels: all, error, warning, info, debug | — |
| `-V`, `--version` | Print version and exit | — |

**Log levels** (from most to least verbose): `verbose`, `debug`, `info`, `warning`, `error`, `critical`.

- `verbose` — highest detail, includes per-SMILES/state output after sampling and full JSON payloads. Use for deep debugging.
- `debug` — standard diagnostic output: configuration details, internal state summaries.
- `info` — normal operation: progress, milestones, results (default).


Sampling Server Mode
--------------------

A sampling server keeps one model loaded and answers requests for new SMILES samples.
The model is defined by a configuration file similar to the one used as argument for the 
`reinvent` command, but including a `server` section. 
`configs/server.toml` is an example. 
The lists the options in the `server` section depend on the type of server:

* **TCP**: requires option `--host` (default: `localhost`) and `--port` to define the
  address the `tcp` server binds to (`0` chooses a free port).
  The request is formulated as JSON string. For servers loading models requiring input 
  SMILES string (e.g., LibInvent, LinkInvent, Mol2Mol, PepInvent), 
  the `smiles` element must be used:

  ```json
  {"smiles": "c1ccccc1[*]", "num_smiles": 10, "seed": 7}
  ```

  A successful response is 
  ```json
  {"status": "success", "molecules": [...]}
  ```

A sampling server can be started with `run_type = "server"`:

```shell
reinvent configs/server.toml
```

Or with the `reinvent_server` command which can start, query, or stop reinvent server processes:

```shell
reinvent_server --start configs/server.toml
reinvent_server --status --type <type> [options]
reinvent_server --stop --type <type> [options]
```



Tutorials / `Jupyter` notebooks
-------------------------------

Basic instructions can be found in the comments in the config examples in
`configs/`.

Notebooks are provided in the `notebooks/` directory and contributed notebooks
and tutorials in `contrib/`.  Please note that we provide the notebooks in
jupytext "light script" format.  To work with the light scripts you will need
to install jupytext.  A few other packages will come in handy too.

```shell
pip install jupytext mols2grid seaborn
```

The Python files in `notebooks/` can then be converted to a notebook e.g.

```shell
jupytext -o Reinvent_demo.ipynb Reinvent_demo.py
```


Scoring Plugins
---------------

The scoring subsystem uses a simple plugin mechanism (Python
[native namespace packages](https://packaging.python.org/en/latest/guides/packaging-namespace-packages/#native-namespace-packages)).  If you
wish to write your own plugin, follow the instructions below.
There is no need to touch any of the REINVENT code. The public
repository contains a [contrib](https://github.com/MolecularAI/REINVENT4/tree/main/contrib/reinvent_plugins/components) directory with some useful examples.

1. Create `/top/dir/somewhere/reinvent\_plugins/components` where `/top/dir/somewhere` is a convenient location for you.
1. Do **not** place a `__init__.py` in either `reinvent_plugins` or `components` as this would break the mechanism.  It is fine to create normal packages within `components` as long as you import those correctly.
1. Place a file whose name starts with `comp_*` into `reinvent_plugins/components` or subdirectories.   Files with different names will be ignored i.e. not imported. The directory will be searched recursively so structure your code as needed but directory/package names must be unique.
1. Tag the scoring component class(es) in that file with the @add\_tag decorator.  More than one component class can be added to the same *comp\_* file. See existing code.
1. Tag at most one dataclass for parameters in the same file, see existing code.  This is optional.
1. The scoring component must return a `ComponentResults` object, which must include at least one score and optional metadata.
1. If the scoring component provides more than one endpoint, you must set the `number_of_endpoints` attribute appropriately. If you set metadata fields, add them to the  `metadata_keys` attribute. 
1. Set or add `/top/dir/somewhere` to the `PYTHONPATH` environment variable or use any other mechanism to extend `sys.path`.
1. The scoring component should now automatically be picked up by REINVENT.

A simple example component is provided at `reinvent_plugins/components/comp_example.py` demonstrating the minimal structure.

Ensure that the component can be imported. The log file will write out an error if not.  Check directly if import is possible:

```Python
from reinvent_plugins.components import comp_myscorer
```


Unit and Integration Tests 
--------------------------

This is primarily for developers and admins/users who wish to ensure that the
installation works.  The information here is not relevant to the practical use
of REINVENT.  Please refer to _Basic Usage_ for instructions on how to use the 
`reinvent` command.

The REINVENT project uses the `pytest` framework for its tests.  Before you run
them you first have to create a configuration file for the tests.

In the project directory, create a `config.json` file in the `configs/` directory.
You can use the example config `example.config.json` as a base.  Make sure that
you set `MAIN_TEST_PATH` to a non-existent directory.  That is where temporary
files will be written during the tests.  If it is set to an existing directory,
that directory will be removed once the tests have finished.

Some tests require a proprietary OpenEye license.  You have to set up a few
things to make the tests read your license.  The simple way is to just set the
`OE_LICENSE` environment variable to the path of the file containing the
license.  

Once you have a configuration and your license can be read, you can run the tests.

```
$ pytest tests --json /path/to/config.json --device cuda
```
