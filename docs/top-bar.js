// Keep the top-level Docs/Blog selection in sync with direct loads and local navigation.
const selectTopPage = (href = window.location.href) => {
  const links = [...document.querySelectorAll("#navbar li.navbar-link > a")];
  const blog = links.find((link) => link.textContent.trim() === "Blog");
  if (!blog) return;
  const target = new URL(href, window.location.href);
  const base = blog.pathname.replace(/\/$/, "");
  const isBlog = target.origin === blog.origin && (target.pathname === base || target.pathname.startsWith(`${base}/`));
  document.documentElement.dataset.siteSection = isBlog ? "blog" : "docs";
  for (const link of links) {
    if (link.textContent.trim() === (isBlog ? "Blog" : "Docs")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
};

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => selectTopPage());
else selectTopPage();
window.addEventListener("popstate", () => selectTopPage());

// The top bar's pages open in this tab, as the dashboard's top bar does; Mintlify opens every
// off-site link in a new one. GitHub, the link to the repository itself, keeps its new tab, as does a modified click.
const repository = (link) => link.hostname === "github.com" && !link.pathname.includes("/blob/");

// The theme control switches straight between light and dark, as the dashboard's button does.
// Both sites share simopus-theme. isDarkMode is what Mintlify reads before this script runs.
const THEME_KEY = "simopus-theme";

const rememberTheme = (mode) => {
  try {
    localStorage.setItem(THEME_KEY, mode);
    localStorage.setItem("isDarkMode", mode === "dark" ? "true" : "false");
  } catch {
    // Private browsing may refuse storage; the theme still applies to this page.
  }
};

const applyTheme = (mode) => {
  const root = document.documentElement;
  root.classList.remove("light", "dark");
  root.classList.add(mode);
  root.setAttribute("data-theme-preference", mode);
  rememberTheme(mode);
};

try {
  const shared = localStorage.getItem(THEME_KEY);
  if (shared === "dark" || shared === "light") applyTheme(shared);
  else {
    const preference = document.documentElement.getAttribute("data-theme-preference");
    if (preference === "dark" || preference === "light") rememberTheme(preference);
  }
} catch {
  // Private browsing may refuse storage.
}

document.addEventListener(
  "pointerdown",
  (event) => {
    const button = event.target instanceof Element && event.target.closest("#theme-preference-menu-trigger");
    if (!button || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    applyTheme(document.documentElement.classList.contains("dark") ? "light" : "dark");
  },
  true,
);

document.addEventListener(
  "click",
  (event) => {
    const themeButton = event.target instanceof Element && event.target.closest("#theme-preference-menu-trigger");
    if (themeButton) {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    // The logo reloads the page you are on, as the curves logo does. Mintlify otherwise
    // sends it to the docs home, so the blog left the article. A modified click still follows the link.
    const logo = event.target instanceof Element && event.target.closest("#navbar a.nav-logo, #navbar a:has(.nav-logo)");
    if (logo && event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      event.stopPropagation();
      window.location.reload();
      return;
    }
    const destination = event.target instanceof Element && event.target.closest("a[href]");
    if (destination && destination.origin === window.location.origin && event.button === 0 &&
        !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) selectTopPage(destination.href);
    const link =
      event.target instanceof Element &&
      event.target.closest("#navbar li.navbar-link a[target=_blank]");
    if (!link || repository(link) || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    window.location.assign(link.href);
  },
  true,
);

// The docs footer repeats the dashboard's: the logo centred on the full page, then the data note
// and the copyright. It is our own element, appended after the page. Mintlify's footer stays where
// the page put it (and is hidden): moving that node makes the next page render an extra copy and
// drop the article.
const renderFooter = () => {
  const root = document.getElementById("root");
  if (!root) return;
  let footer = document.getElementById("simopus-footer");
  if (!footer) {
    const light = document.querySelector('#navbar img[src*="logo-light"]')?.getAttribute("src");
    const dark = document.querySelector('#navbar img[src*="logo-dark"]')?.getAttribute("src");
    if (!light && !dark) return;
    footer = document.createElement("footer");
    footer.id = "simopus-footer";
    footer.className = "site-footer";
    const content = document.createElement("simopus-footer");
    content.setAttribute("logo-light", light || dark);
    content.setAttribute("logo-dark", dark || light);
    footer.append(content);
  }
  if (root.lastElementChild !== footer) root.append(footer);
};

renderFooter();
new MutationObserver(renderFooter).observe(document.body, { childList: true, subtree: true });
