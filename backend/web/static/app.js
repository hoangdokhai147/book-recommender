// The only script on the site: toggling a heart without reloading.
//
// A form would work, but submitting one re-runs the search behind it — another
// second of CPU embedding the same query, and a second `searched` row in the
// event log. With no JavaScript the rest of the site still works; only this
// button stops responding.
document.addEventListener("click", async (event) => {
  const button = event.target.closest(".heart");
  if (!button) return;

  const wasSaved = button.getAttribute("aria-pressed") === "true";
  button.disabled = true;
  button.classList.remove("failed");
  try {
    const response = await fetch(`/api/favorites/${button.dataset.bookId}`, {
      method: wasSaved ? "DELETE" : "POST",
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    button.setAttribute("aria-pressed", String(!wasSaved));
    button.textContent = wasSaved ? "\u2661" : "\u2665";
    button.title = wasSaved ? "Save this book" : "Remove from saved";
  } catch {
    // Say nothing clever: leave the button as it was and mark it, so the
    // display never claims a change the server did not make.
    button.classList.add("failed");
    button.title = "Could not reach the server — try again";
  } finally {
    button.disabled = false;
  }
});
