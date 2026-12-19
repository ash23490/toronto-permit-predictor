const form = document.getElementById("permit-form");
const result = document.getElementById("result");
const button = form.querySelector("button");

// Find dropdowns that support Other
const otherSelects = form.querySelectorAll(
    "[data-allow-other]"
);

// Show or hide custom input fields
otherSelects.forEach(select => {

    select.addEventListener("change", () => {

        const otherInput = document.getElementById(
            select.id + "_other"
        );

        const isOther = select.value === "__other__";

        otherInput.hidden = !isOther;
        otherInput.disabled = !isOther;
        otherInput.required = isOther;

    });

});


form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const formData = new FormData(form);
    const permitData = Object.fromEntries(formData.entries());

    // Replace Other with the user's actual input
    for (const select of otherSelects) {

        if (select.value === "__other__") {

            permitData[select.name] = document.getElementById(
                select.id + "_other"
            ).value;

        }

    }

    // Convert empty inputs into null
    for (const key in permitData) {

        if (permitData[key].trim() === "") {
            permitData[key] = null;
        }

    }

    button.disabled = true;
    result.textContent = "Generating prediction...";

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(permitData)

        });

        // Handle unexpected non-JSON responses
        const contentType = response.headers.get("content-type") || "";

        if (!contentType.includes("application/json")) {
            throw new Error(
                "Unexpected server response. Please try again."
            );
        }

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        result.textContent =
            `Estimated processing time: ${Math.round(data.predicted_days)} days`;

    } catch (error) {

        result.textContent = `Error: ${error.message}`;

    } finally {

        button.disabled = false;

    }

});