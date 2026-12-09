
import nbformat
from pathlib import Path

notebook_folder = Path(".")

notebook_files = [
    "merged_1_4.ipynb",
    "transfer_learning_aug.ipynb"
]

merged_notebook = nbformat.v4.new_notebook()

for filename in notebook_files:

    notebook_path = notebook_folder / filename
    notebook = nbformat.read(notebook_path, as_version=4)

    merged_notebook.cells.append(
        nbformat.v4.new_markdown_cell(
            f"# {filename.replace('.ipynb', '').replace('_', ' ').title()}"
        )
    )

    merged_notebook.cells.extend(notebook.cells)

output_path = notebook_folder / "merged_1_5.ipynb"

nbformat.write(merged_notebook, output_path)

print(f"Successfully created: {output_path}")

