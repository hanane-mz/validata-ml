const form = document.getElementById("validationForm");
const btn  = document.getElementById("submitBtn");
const resBox = document.getElementById("result");
const statusBadge = document.getElementById("statusBadge");
const confidenceEl = document.getElementById("confidence");
const details = document.getElementById("details");
const errorBox = document.getElementById("errorBox");
const errorText = document.getElementById("errorText");
const debugEl = document.getElementById("debug");

// IMPORTANT: ne JAMAIS appeler checkValidity() / reportValidity()
// sinon le navigateur ré-affiche ses bulles
form.addEventListener("submit", async (e) => {
  e.preventDefault();

  errorBox.style.display = "none";
  resBox.style.display = "none";
  btn.disabled = true;

  // Nettoyage des messages natifs si certains navigateurs en gardent
  document.querySelectorAll("input").forEach(i => i.setCustomValidity && i.setCustomValidity(""));

  const formData = new FormData(form);

  try {
    const resp = await fetch("/predict", { method: "POST", body: formData });
    const data = await resp.json();
    debugEl.textContent = JSON.stringify(data, null, 2);

    if (!resp.ok) throw new Error(data.error || "Server error");

    const status = (data.status || "").toLowerCase();
    statusBadge.textContent = status === "valide" ? "VALIDE" : "INVALIDE";
    statusBadge.className = "badge " + (status === "valide" ? "ok" : "ko");

    if (typeof data.confidence === "number") {
      const pct = Math.round(data.confidence * 100);
      confidenceEl.textContent = `• confidence: ${pct}%`;
    } else {
      confidenceEl.textContent = "";
    }

    const invalid = data.invalid_fields || [];
    if (invalid.length) {
      details.innerHTML = "<b>Invalid fields:</b><ul>" + invalid.map(f => `<li>${f}</li>`).join("") + "</ul>";
    } else {
      details.innerHTML = "<b>No issues detected.</b>";
    }

    resBox.style.display = "block";
  } catch (err) {
    errorText.textContent = err.message;
    errorBox.style.display = "block";
  } finally {
    btn.disabled = false;
  }
});
