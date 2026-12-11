// Drag and drop upload handler
const uploadArea = document.getElementById("upload-area");
const fileInput = document.getElementById("file-input");
const previewContainer = document.getElementById("preview-container");
const previewImg = document.getElementById("preview-img");
const removeBtn = document.getElementById("remove-btn");
const submitBtn = document.getElementById("submit-btn");

if (uploadArea && fileInput) {
    ["dragenter", "dragover"].forEach(evt => {
        uploadArea.addEventListener(evt, e => {
            e.preventDefault();
            uploadArea.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(evt => {
        uploadArea.addEventListener(evt, e => {
            e.preventDefault();
            uploadArea.classList.remove("drag-over");
        });
    });

    uploadArea.addEventListener("drop", e => {
        const file = e.dataTransfer.files[0];
        if (file) showPreview(file);
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files[0]) showPreview(fileInput.files[0]);
    });

    if (removeBtn) {
        removeBtn.addEventListener("click", () => {
            fileInput.value = "";
            previewContainer.style.display = "none";
            uploadArea.style.display = "block";
        });
    }
}

function showPreview(file) {
    const reader = new FileReader();
    reader.onload = e => {
        if (previewImg) previewImg.src = e.target.result;
        if (previewContainer) previewContainer.style.display = "block";
        if (uploadArea) uploadArea.style.display = "none";
    };
    reader.readAsDataURL(file);
}

// Loading spinner on form submit
const predictForm = document.getElementById("predict-form");
if (predictForm && submitBtn) {
    predictForm.addEventListener("submit", () => {
        submitBtn.textContent = "Analyzing...";
        submitBtn.disabled = true;
    });
}
