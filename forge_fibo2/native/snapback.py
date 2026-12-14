# FIBO 2 support for Forge Neo
# What the stand-alone Snapback extension asks a model: whether the picture just made is an edit, and what to restore
# it from. Snapback puts back, from the picture that was edited, the pixels an edit did not change; it calls the
# engine's snapback_info(p, image) (engine.py), answered here. This extension has no snapback of its own.
#
# An edit Snapback can restore is an img2img edit of one picture: Forge resizes the img2img picture to the result's
# size, and caption.edit_images hands a single picture to the model at that size, so the edit lines up with it pixel
# for pixel. Not one: inpainting (Forge pastes the original back by the mask itself), an edit with ImageStitch
# pictures (each goes to its own trained size), a size whose sides are not multiples of 16 (the picture is cropped
# and scaled to them, so it no longer lines up), a masked edit (inpainting, or "Resize and fill" sides the model
# draws anew: masking.py), and plain image-to-image ("[FIBO 2] Enable Reference" off).

from . import masking, settings

# the layout of the answer, the preset Snapback picks for this model, and the side the picture is cropped to
INFO_VERSION = 1
PRESET = "fibo2"
MULTIPLE = 16


def stitched(p) -> list:
    """The pictures ImageStitch adds to p, as PIL images; none when it is off."""
    runner = getattr(p, "scripts", None)
    for script in getattr(runner, "alwayson_scripts", None) or ():
        if script.title() == "ImageStitch Integrated":
            try:
                enable, references, *_ = p.script_args[script.args_from:script.args_to]
                return script.extract_images(references) if enable and references else []
            except Exception:  # arguments not shaped as its UI makes them
                return []
    return []


def source_picture(p, size: tuple[int, int]):
    """The img2img picture of the image being finished, as Forge handed it to the model: flattened and resized to
    the generation's size by its resize mode. None when there is none of that size."""
    from modules import images
    from modules.shared import opts
    from PIL import Image

    pictures = getattr(p, "init_images", None)
    if not pictures:
        return None
    index = int(getattr(p, "batch_index", 0) or 0)
    picture = pictures[index] if index < len(pictures) else pictures[0]
    if not isinstance(picture, Image.Image):
        return None
    picture = images.flatten(picture, opts.img2img_background_color)
    resize_mode = getattr(p, "resize_mode", 0)
    if picture.size != size and resize_mode in (0, 1, 2):
        picture = images.resize_image(resize_mode, picture, size[0], size[1])
    return picture if picture.size == size else None


def edit_info(p, image):
    """None, or for an edit of one img2img picture: the picture at the size of `image` ("reference"), the size the
    model saw it at ("seen_size", the result's own), the preset ("preset") and the layout version ("version")."""
    if not settings.references_enabled():
        return None
    if getattr(p, "image_mask", None) is not None or masking.current() is not None:
        return None
    if any(side % MULTIPLE for side in image.size):
        return None
    if stitched(p):
        return None
    source = source_picture(p, image.size)
    if source is None:
        return None
    return {"version": INFO_VERSION, "reference": source, "seen_size": image.size, "preset": PRESET}
