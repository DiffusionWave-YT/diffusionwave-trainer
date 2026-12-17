import tomllib

import tomli_w


PRESETS = {
    "ideogram4.6": "Base_RTX5090_Ideogram46.toml",
    "krea2": "Base_RTX5090_Krea2.toml",
    "minimax_h3": "Base_RTX5090_H3_Ref2VA.toml",
}


def initial_profile(project):
    defaults = project.defaults()
    filename = PRESETS.get(defaults["model_id"])
    if not filename:
        return defaults
    path = project.ROOT / "presets" / filename
    if not path.is_file():
        return defaults
    profile = project.read(path)
    profile["data"] = defaults["data"]
    return profile


def install_profiles(root):
    for model, filename in PRESETS.items():
        folder = root / "profiles" / model
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / filename
        template = root / "presets" / filename
        profile = tomllib.loads(template.read_text(encoding="utf-8"))
        if (root / "datasets").is_dir():
            profile["data"] = "datasets"
        try:
            with dest.open("xb") as stream:
                tomli_w.dump(profile, stream)
        except FileExistsError:
            continue
