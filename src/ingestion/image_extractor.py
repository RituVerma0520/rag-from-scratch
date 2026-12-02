import pymupdf


def extract_page_images(
    page: pymupdf.Page,
    document_id: str
) -> list[dict]:
    """Extract raster image metadata from a PDF page."""

    images = []

    image_infos = page.get_image_info(xrefs=True)

    for image_index, info in enumerate(image_infos):

        image_record = {
            "image_id": (
                f"{document_id}_"
                f"p{page.number + 1}_"
                f"img{image_index + 1}"
            ),
            "page_number": page.number + 1,
            "image_index": image_index,
            "xref": info["xref"],
            "width": info["width"],
            "height": info["height"],
            "bbox": list(info["bbox"])
        }

        images.append(image_record)

    return images