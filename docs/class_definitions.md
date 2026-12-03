# Class definitions

Smart Waste-Sorting Assistant, Deep Learning (FMISB21502) final project.

The model has **7 outputs**: six waste classes and one reject class. A photo shows one main item. The label says what that item is made of or what it is.

| Class | Definition | Typical items | Borderline cases |
|---|---|---|---|
| **electronics** | Devices and parts that run on electricity or contain electronic parts. | laptop, phone, charger, remote control | A device with a plastic or metal case is still electronics. |
| **glass** | Items made mainly of glass. | glass jar, glass bottle, perfume bottle, drinking glass | A glass jar with a metal lid: glass. |
| **metal** | Items made mainly of metal. | drink can, metal pot, tin | A shiny can can look like glass; the material decides, not the look. |
| **organic** | Food and plant waste that rots. | fruit and vegetable pieces, food leftovers | Food in a package: the food is the item only if the package is not the main object. |
| **paper** | Paper and cardboard. | sheets, crumpled paper, cardboard box, newspaper | Paper with a plastic coating: paper. |
| **plastic** | Items made mainly of plastic. | yoghurt cup, plastic bottle, plastic packaging | Transparent plastic can look like glass; the material decides. |
| **reject** | Anything that is **not one of the six waste classes, or not an item at all**. Not waste sorting material, or something the model should not name. | a sandal, a wire hanger, a plate, an empty table or floor | No electronic items belong here. If it is a device, it is electronics. |

## Not classes

- **Municipal** (mixed or general waste) is one of the 7 categories in the shared course dataset. We did not use it: it has no single look, and we had no time to collect enough own photos.
- **Uncertain_Review** in the shared dataset is a pile for photos that need a second look. It is not a class and the model never outputs it.
- The model's **"unsure"** answer is not a class either. It is shown when the top probability is below 0.90 (see the model card).

## Labelling rules

1. One photo, one label, for the main item in the picture.
2. The label follows the main material of the item (glass, metal, plastic, paper). Devices are electronics whatever the case is made of.
3. If the item is not one of the six classes, or there is no clear item, the label is `reject`.
4. Photos where the second person disagreed in the label cross-check (4 of 50) are edge cases and were kept with their original label.

## Photo rules (from the course dataset note)

- Own photos only, no images from the web. File names: `TeamName_StudentName_Category_Number.jpg`.
- No faces and no personal text. GPS data is removed from all photos.
- Shared photos from other teams are for the course only and are not redistributed publicly. Own photos and shared photos are documented separately.
