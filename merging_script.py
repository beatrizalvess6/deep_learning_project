
import nbformat
from pathlib import Path

# Notebooks to merge, in order
notebook_files = [
    "data_preprocessing.ipynb",
    "cnn.ipynb",
    "cnn_aug.ipynb",
    "transfer_learning.ipynb"
]

# Create an empty notebook
merged_notebook = nbformat.v4.new_notebook()

for filename in notebook_files:

    notebook_path = filename
    notebook = nbformat.read(notebook_path, as_version=4)

    # Add a section heading
    merged_notebook.cells.append(
        nbformat.v4.new_markdown_cell(
            f"# {filename.replace('.ipynb', '').replace('_', ' ').title()}"
        )
    )

    # Append all cells, including outputs
    merged_notebook.cells.extend(notebook.cells)

# Save the merged notebook
output_path = "merged_1_4.ipynb"

nbformat.write(merged_notebook, output_path)

print(f"Successfully created: {output_path}")
