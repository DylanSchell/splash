"""Install, without the Hub, the models the Hugging Face cache holds whole
that Splash serves: what other tools, or another Splash such as a source
checkout, downloaded there. First it gives the installations an earlier
release made the record the app offers their options by
(upstream.bring_records_current). The desktop app runs it as it launches, so
that it offers those models beside the ones it downloaded, each with the
options it has:

    python install/cached.py [--models DIR] [--records [--first MODEL]]

A repository it cannot serve installs nothing: a model of no family Splash
serves, one missing files, or no model at all, such as a draft. A model that
generates images or videos is made of files of several repositories, and
installs once the cache holds them all (generation_models.MODELS).

Before it installs, it removes the partial files killed downloads left in
the cache (hub.remove_abandoned_downloads), as the app's Cancel and Quit
leave them.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script: import its siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from . import models, paths

SUGGESTED = Path(__file__).with_name("suggested-models.tsv")


def suggested():
    by_repository = {}
    for line in SUGGESTED.read_text().splitlines():
        if line and not line.startswith("#"):
            model = line.split("\t", 1)[0]
            by_repository.setdefault(model.split(":")[0], []).append(model)
    return by_repository


def candidates(name, files, suggested_models):
    """The model IDs the repository's cached files may install as: one for
    each GGUF target held whole, else the repository itself."""
    from . import upstream

    def selects(model_id, target):
        """Whether model_id selects exactly target's files."""
        try:
            chosen = upstream.select_gguf(files, models.split_model_id(model_id)[1])
        except models.ModelError:
            return False
        return sorted(chosen[0]) == sorted(target.files)

    model = name.split("/")[1].lower().removesuffix("-gguf").split("-")
    targets = [(f"{name}:{t.name}", t) for t in upstream.folder_targets(files)]
    for target in upstream.root_targets(files):
        words = target.name.split("-")
        shared = os.path.commonprefix([[w.lower() for w in words], model])
        variant = "-".join(words[max(len(shared), 1) :])
        targets.append((f"{name}:{variant}" if variant else name, target))
    ids = []
    for own, target in targets:
        for model_id in (*suggested_models.get(name, ()), own):
            if selects(model_id, target):
                ids.append(model_id)
                break
    return ids or [name]


def present(link, **options):
    """Whether the files a start with options (assembly.reused) takes of the installation
    at link are on this Mac."""
    from . import assembly

    record = assembly.recorded(link)
    return record is not None and all(
        Path(entry["path"]).exists()
        for entry in assembly.reused(record, **options).values()
    )


def installed(repository, selection):
    """Whether selection's model is installed, at any commit, by its own ID or by another
    that links the GGUF files it names."""
    from . import assembly, hub, upstream

    if present(selection.link):
        return True
    try:
        names, _ = upstream.select_gguf(repository.files, selection.variant)
    except models.ModelError:
        return False  # no GGUF: its repository has one ID
    snapshot = hub.folder_name(repository.name) + "/snapshots/*/"
    for link in models.selection_links(selection.models_root):
        if link.parent.name == ".selections":
            continue  # of Text only or other options
        record = assembly.recorded(link)
        linked = [Path(e["path"]) for e in record["files"].values()] if record else []
        if all(any(path.match(snapshot + name) for path in linked) for name in names):
            if present(link):
                return True
    return False


def install_cached(models_root):
    """Install each model the Hub cache holds whole whose installation in
    models_root is not on this Mac (present) by any of its IDs (spellings),
    without the Hub: one whose files are gone installs again from the files
    the cache holds now."""
    from . import diffusion, generation_models, hub, upstream

    for model in generation_models.MODELS:
        selection = models.Selection.of(models_root, model.name)
        if not present(selection.link):
            with (
                contextlib.suppress(models.ModelError, OSError),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                # First: prepare starts the engine to ask whether this Mac can run it.
                if not diffusion.lacking(selection):
                    diffusion.prepare(selection)
    suggested_models = suggested()
    for name in hub.cached_repositories():
        try:
            repository = hub.Repository.resolve(name)
        except (models.ModelError, OSError):
            continue
        for model in candidates(name, repository.files, suggested_models):
            try:
                selection = models.Selection.of(models_root, model)
                if installed(repository, selection):
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    upstream.prepare(selection)
            except (models.ModelError, OSError):
                pass  # the installer refuses it


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=Path, default=paths.MODELS)
    parser.add_argument(
        "--records",
        action="store_true",
        help="only bring the installations' records up to date, which takes "
        "a second, and install nothing",
    )
    parser.add_argument(
        "--first", metavar="MODEL", help="the model whose record comes first"
    )
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from . import upstream

    with contextlib.redirect_stdout(io.StringIO()):
        upstream.bring_records_current(args.models, args.first)
    if not args.records:
        from . import hub

        hub.remove_abandoned_downloads()
        install_cached(args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
