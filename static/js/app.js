/* PySVOrbit web interface: colour theme, upload form, result tabs,
   point selection and the interactive Plotly figures. */
(function () {
  "use strict";

  var root = document.documentElement;
  var THEME_KEY = "pysvorbit-theme";
  var darkQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function $(sel, ctx) { return (ctx || document).querySelector(sel); }
  function $$(sel, ctx) { return Array.prototype.slice.call((ctx || document).querySelectorAll(sel)); }
  function clone(obj) { return JSON.parse(JSON.stringify(obj)); }

  /* ---------------- Colour theme ---------------- */

  function currentTheme() {
    var forced = root.getAttribute("data-theme");
    if (forced === "light" || forced === "dark") return forced;
    return darkQuery && darkQuery.matches ? "dark" : "light";
  }

  var THEME_LABELS = {
    auto: "Colour theme: automatic (follows your device)",
    light: "Colour theme: light",
    dark: "Colour theme: dark"
  };

  function setThemePreference(pref) {
    root.setAttribute("data-theme-pref", pref);
    if (pref === "light" || pref === "dark") root.setAttribute("data-theme", pref);
    else root.removeAttribute("data-theme");
    try { localStorage.setItem(THEME_KEY, pref); } catch (e) { /* storage unavailable */ }
    labelThemeButton();
    document.dispatchEvent(new CustomEvent("pysv:theme"));
  }

  function labelThemeButton() {
    var btn = $("#themeToggle");
    if (!btn) return;
    var pref = root.getAttribute("data-theme-pref") || "auto";
    btn.title = THEME_LABELS[pref];
    btn.setAttribute("aria-label", THEME_LABELS[pref] + ". Select to change.");
  }

  function initTheme() {
    var btn = $("#themeToggle");
    labelThemeButton();
    if (btn) {
      btn.addEventListener("click", function () {
        var order = ["auto", "light", "dark"];
        var pref = root.getAttribute("data-theme-pref") || "auto";
        setThemePreference(order[(order.indexOf(pref) + 1) % order.length]);
      });
    }
    if (darkQuery) {
      var onChange = function () {
        if ((root.getAttribute("data-theme-pref") || "auto") === "auto") {
          document.dispatchEvent(new CustomEvent("pysv:theme"));
        }
      };
      if (darkQuery.addEventListener) darkQuery.addEventListener("change", onChange);
      else if (darkQuery.addListener) darkQuery.addListener(onChange);
    }
  }

  /* ---------------- Busy buttons ---------------- */

  function setBusy(btn, text) {
    if (!btn || btn.getAttribute("aria-busy") === "true") return;
    btn.setAttribute("aria-busy", "true");
    btn.setAttribute("data-label", btn.innerHTML);
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" aria-hidden="true"></span>' + text;
  }

  function clearBusy() {
    $$("[aria-busy='true']").forEach(function (btn) {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      if (btn.hasAttribute("data-label")) btn.innerHTML = btn.getAttribute("data-label");
    });
  }

  function initBusyForms() {
    $$("form[data-busy]").forEach(function (form) {
      form.addEventListener("submit", function (e) {
        var btn = e.submitter || $("[type=submit]", form);
        // Wait until every other handler has run (one may stop the submission)
        // and the browser has read the form, so a clicked button's own name
        // and value are still sent.
        setTimeout(function () {
          if (e.defaultPrevented) return;
          setBusy(btn, (btn && btn.getAttribute("data-busy")) || form.getAttribute("data-busy"));
        }, 0);
      });
    });
    $$("form[data-confirm]").forEach(function (form) {
      form.addEventListener("submit", function (e) {
        if (!window.confirm(form.getAttribute("data-confirm"))) e.preventDefault();
      });
    });
    // Coming back with the browser's Back button shows the page as it was left.
    window.addEventListener("pageshow", function (e) { if (e.persisted) clearBusy(); });
  }

  /* ---------------- Upload form ---------------- */

  function initFitForm() {
    var form = $("#fitForm");
    if (!form) return;
    var panels = $$("[data-mode-panel]", form);
    var fileInput = $("#datafile", form);
    var zone = $(".dropzone", form);
    var fileName = $("[data-file-name]", form);
    var error = $("[data-file-error]", form);

    function mode() {
      var checked = $("input[name=input_mode]:checked", form);
      return checked ? checked.value : "sample";
    }
    function syncPanels() {
      panels.forEach(function (p) { p.hidden = p.getAttribute("data-mode-panel") !== mode(); });
      if (error) error.hidden = true;
    }
    function showFile() {
      var has = fileInput.files && fileInput.files.length > 0;
      fileName.textContent = has ? fileInput.files[0].name : "";
      if (has) {
        var upload = $("input[name=input_mode][value=upload]", form);
        if (upload && !upload.checked) { upload.checked = true; syncPanels(); }
        if (error) error.hidden = true;
      }
    }

    $$("input[name=input_mode]", form).forEach(function (r) { r.addEventListener("change", syncPanels); });
    syncPanels();

    if (fileInput && zone) {
      fileInput.addEventListener("change", showFile);
      ["dragenter", "dragover"].forEach(function (type) {
        zone.addEventListener(type, function (e) { e.preventDefault(); zone.classList.add("is-over"); });
      });
      ["dragleave", "drop"].forEach(function (type) {
        zone.addEventListener(type, function (e) { e.preventDefault(); zone.classList.remove("is-over"); });
      });
      zone.addEventListener("drop", function (e) {
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
          try { fileInput.files = e.dataTransfer.files; } catch (err) { return; }
          showFile();
        }
      });
      showFile();
    }

    form.addEventListener("submit", function (e) {
      if (mode() === "upload" && !(fileInput.files && fileInput.files.length)) {
        e.preventDefault();
        if (error) error.hidden = false;
        if (zone) zone.scrollIntoView({ block: "center", behavior: "smooth" });
        return;
      }
      if (!$$("input[name^=fit_]:checked", form).length) {
        e.preventDefault();
        var chipError = $("[data-chip-error]", form);
        if (chipError) { chipError.hidden = false; chipError.scrollIntoView({ block: "center", behavior: "smooth" }); }
      }
    });
    $$("input[name^=fit_]", form).forEach(function (cb) {
      cb.addEventListener("change", function () {
        var chipError = $("[data-chip-error]", form);
        if (chipError && cb.checked) chipError.hidden = true;
      });
    });
  }

  /* ---------------- Result tabs ---------------- */

  function initTabs() {
    var list = $("[role=tablist]");
    if (!list) return;
    var tabs = $$("[role=tab]", list);
    var panels = tabs.map(function (t) { return document.getElementById(t.getAttribute("aria-controls")); });

    function select(index, opts) {
      opts = opts || {};
      tabs.forEach(function (tab, k) {
        var on = k === index;
        tab.setAttribute("aria-selected", on ? "true" : "false");
        tab.tabIndex = on ? 0 : -1;
        if (panels[k]) panels[k].hidden = !on;
      });
      if (opts.focus) tabs[index].focus();
      if (opts.remember && history.replaceState) history.replaceState(null, "", "#" + panels[index].id);
      if (opts.scroll) {
        var top = list.getBoundingClientRect().top + window.pageYOffset;
        if (window.pageYOffset > top) window.scrollTo(0, top);
      }
      document.dispatchEvent(new CustomEvent("pysv:tab", { detail: { id: panels[index].id } }));
    }

    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function (e) {
        e.preventDefault();
        select(i, { remember: true, scroll: true });
      });
      tab.addEventListener("keydown", function (e) {
        var next = null;
        if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next !== null) { e.preventDefault(); select(next, { focus: true, remember: true }); }
      });
    });

    function fromHash() {
      var id = decodeURIComponent(location.hash.slice(1));
      var target = id ? document.getElementById(id) : null;
      var index = 0;
      if (target) {
        panels.forEach(function (p, k) { if (p && (p === target || p.contains(target))) index = k; });
      }
      select(index);
      if (target && panels.indexOf(target) < 0) {
        setTimeout(function () { target.scrollIntoView({ block: "start" }); }, 0);
      }
    }
    window.addEventListener("hashchange", fromHash);
    fromHash();
  }

  /* ---------------- Point selection ---------------- */

  function initPointTables() {
    var form = $("#refitForm");
    if (!form) return;
    var counter = $("[data-selection-count]", form);

    function update() {
      var boxes = $$("input[type=checkbox][name*=_keep_]", form);
      var used = boxes.filter(function (b) { return b.checked; }).length;
      boxes.forEach(function (b) {
        var row = b.closest("tr");
        if (row) row.classList.toggle("is-excluded", !b.checked);
      });
      if (counter) {
        counter.textContent = used + " of " + boxes.length + " points selected" +
          (used < boxes.length ? " (" + (boxes.length - used) + " left out)" : "");
      }
    }
    form.addEventListener("change", update);
    form.addEventListener("click", function (e) {
      var btn = e.target.closest("[data-check-table]");
      if (!btn) return;
      var value = btn.getAttribute("data-value") === "1";
      $$("#" + btn.getAttribute("data-check-table") + " input[type=checkbox]").forEach(function (cb) { cb.checked = value; });
      update();
    });
    update();
  }

  // Kept for any older page that still calls it.
  window.setAllChecks = function (tableId, checked) {
    $$("#" + tableId + " input[type=checkbox]").forEach(function (cb) { cb.checked = checked; });
  };

  /* ---------------- Plots ---------------- */

  // The server draws every figure in the light theme with these exact
  // colours. Each pair is [light, dark]; the dark steps were checked for
  // contrast and colour-blind separation on the dark surface #141922.
  var COLOUR_PAIRS = [
    ["#1f77b4", "#4c9be8"],                   // primary star (blue)
    ["#d62728", "#ef6464"],                   // secondary star (red)
    ["#2ca02c", "#3daa55"],                   // line of nodes (green)
    ["#9467bd", "#a385ea"],                   // line of apsides (purple)
    ["#1e293b", "#e2e8f0"],                   // ink: fitted orbit, zero lines
    ["#64748b", "#94a3b8"],                   // muted: initial orbit, rms lines
    ["#cbd5e1", "#475569"],                   // shading of repeated phases
    ["rgba(31,119,180,0.15)", "rgba(76,155,232,0.22)"]  // box fill
  ];
  var SURFACES = {
    light: { paper: "#ffffff", text: "#1e293b", grid: "#e2e8f0", axis: "#94a3b8", label: "rgba(255,255,255,0.85)" },
    dark: { paper: "#141922", text: "#e2e8f0", grid: "#263042", axis: "#526079", label: "rgba(20,25,34,0.85)" }
  };
  var colourIndex = {};
  COLOUR_PAIRS.forEach(function (pair) {
    pair.forEach(function (c) { colourIndex[c.replace(/\s+/g, "").toLowerCase()] = pair; });
  });

  function mapColour(c, theme) {
    if (Array.isArray(c)) return c.map(function (x) { return mapColour(x, theme); });
    if (typeof c !== "string") return c;
    var pair = colourIndex[c.replace(/\s+/g, "").toLowerCase()];
    return pair ? pair[theme === "dark" ? 1 : 0] : c;
  }
  function recolour(obj, keys, theme) {
    if (!obj) return;
    keys.forEach(function (k) { if (obj[k] !== undefined) obj[k] = mapColour(obj[k], theme); });
  }

  // A copy of a figure drawn for the light or the dark theme.
  function themed(fig, theme) {
    var f = clone({ data: fig.data || [], layout: fig.layout || {} });
    var s = SURFACES[theme];
    var L = f.layout;
    L.paper_bgcolor = s.paper;
    L.plot_bgcolor = s.paper;
    L.font = Object.assign({}, L.font, { color: s.text });
    Object.keys(L).forEach(function (key) {
      if (/^[xy]axis\d*$/.test(key) && L[key]) {
        Object.assign(L[key], { gridcolor: s.grid, linecolor: s.axis, tickcolor: s.axis, zerolinecolor: s.grid });
      }
    });
    (L.annotations || []).forEach(function (a) {
      if (a.bgcolor) a.bgcolor = s.label;
      if (a.font) recolour(a.font, ["color"], theme);
    });
    (L.shapes || []).forEach(function (sh) {
      recolour(sh, ["fillcolor"], theme);
      recolour(sh.line, ["color"], theme);
    });
    f.data.forEach(function (tr) {
      recolour(tr, ["fillcolor"], theme);
      recolour(tr.marker, ["color"], theme);
      if (tr.marker) recolour(tr.marker.line, ["color"], theme);
      recolour(tr.line, ["color"], theme);
      recolour(tr.error_y, ["color"], theme);
      recolour(tr.error_x, ["color"], theme);
      recolour(tr.textfont, ["color"], theme);
    });
    return f;
  }

  var plots = [];          // {id, title, heading, base, rendered}
  var PLOT_CONFIG = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"]
  };

  function fileName(p) {
    return "pysvorbit_" + (p.heading || p.title).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  }
  // On the page the plots have no floating toolbar, which would cover the
  // legend: drag to zoom, double-click to reset, and the card's own buttons
  // save or enlarge the plot. The enlarged view keeps the full toolbar.
  function plotConfig(p, withToolbar) {
    return Object.assign({}, PLOT_CONFIG, {
      displayModeBar: withToolbar ? true : false,
      toImageButtonOptions: { format: "png", scale: 2, filename: fileName(p) }
    });
  }

  function renderPlot(p) {
    var el = document.getElementById(p.id);
    if (!el || !window.Plotly) return;
    el.innerHTML = "";
    var f = themed(p.base, currentTheme());
    window.Plotly.newPlot(el, f.data, f.layout, plotConfig(p));
    p.rendered = true;
  }

  function currentFigure(p) {
    var gd = document.getElementById(p.id);
    if (p.rendered && gd && gd.data && gd.layout) return { data: gd.data, layout: gd.layout };
    return p.base;
  }

  function retheme() {
    var theme = currentTheme();
    plots.forEach(function (p) {
      if (!p.rendered) return;
      var f = themed(currentFigure(p), theme);
      window.Plotly.react(p.id, f.data, f.layout, plotConfig(p));
    });
    var modalPlot = document.getElementById("modalPlot");
    if (modalPlot && modalPlot.data && modalPlot._pysv) {
      var m = themed({ data: modalPlot.data, layout: modalPlot.layout }, theme);
      window.Plotly.react(modalPlot, m.data, m.layout, plotConfig(modalPlot._pysv, true));
    }
  }

  function markerTraces(gd) {
    var idx = [];
    (gd.data || []).forEach(function (tr, i) {
      var mode = tr.mode || "";
      if (mode.indexOf("markers") >= 0 && !(tr.meta && tr.meta.marker_editable === false)) idx.push(i);
    });
    return idx;
  }
  function restyleMarkers(id, update) {
    var gd = document.getElementById(id);
    if (!gd || !gd.data || !window.Plotly) return;
    var idx = markerTraces(gd);
    if (idx.length) window.Plotly.restyle(gd, update, idx);
  }
  // Also used by older pages.
  window.setMarkerColor = function (id, colour) { restyleMarkers(id, { "marker.color": colour }); };
  window.setMarkerSize = function (id, size) { restyleMarkers(id, { "marker.size": parseFloat(size) }); };
  window.setMarkerSymbol = function (id, symbol) { restyleMarkers(id, { "marker.symbol": symbol }); };

  /* Enlarged view */
  var lastFocus = null;
  function openModal(p) {
    var modal = $("#plotModal");
    if (!modal || !window.Plotly) return;
    lastFocus = document.activeElement;
    modal.hidden = false;
    document.body.style.overflow = "hidden";
    var title = $("#modalTitle", modal);
    if (title) title.textContent = p.heading || p.title;
    var f = themed(currentFigure(p), currentTheme());
    delete f.layout.height;
    delete f.layout.width;
    f.layout.autosize = true;
    // A vertical toolbar in a wider right margin, clear of the legend.
    f.layout.modebar = { orientation: "v" };
    f.layout.margin = Object.assign({}, f.layout.margin, { r: 56 });
    var gd = document.getElementById("modalPlot");
    gd._pysv = p;
    window.Plotly.newPlot(gd, f.data, f.layout, plotConfig(p, true));
    var close = $("[data-close-modal]", modal);
    if (close) close.focus();
  }
  function closeModal() {
    var modal = $("#plotModal");
    if (!modal || modal.hidden) return;
    modal.hidden = true;
    document.body.style.overflow = "";
    if (window.Plotly) window.Plotly.purge("modalPlot");
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  // Kept for any older page that still calls them.
  window.forceClosePlotModal = closeModal;
  window.closePlotModal = closeModal;

  function initPlots() {
    var dataEl = $("#plot-data");
    if (!dataEl) return;
    var items = [];
    try { items = JSON.parse(dataEl.textContent); } catch (e) { items = []; }
    items.forEach(function (item, i) {
      var base;
      try { base = JSON.parse(item.fig_json); } catch (e) { return; }
      var id = "plot" + (i + 1);
      var card = document.getElementById(id);
      var h = card && card.closest(".plot-card") ? $("h3", card.closest(".plot-card")) : null;
      plots.push({ id: id, title: item.title || "", heading: h ? h.textContent.trim() : "",
                   base: base, rendered: false });
    });

    // Draw the figures the first time their tab is opened (or at once on a
    // page without tabs), and fit them to the panel each time it reopens.
    function renderAll() {
      plots.forEach(function (p) {
        if (!p.rendered) renderPlot(p);
        else if (window.Plotly) window.Plotly.Plots.resize(p.id);
      });
    }
    document.addEventListener("pysv:tab", function (e) { if (e.detail.id === "plots") renderAll(); });
    if (!$("[role=tablist]")) renderAll();
    document.addEventListener("pysv:theme", retheme);

    function plotById(id) {
      for (var i = 0; i < plots.length; i++) if (plots[i].id === id) return plots[i];
      return null;
    }

    document.addEventListener("click", function (e) {
      var btn = e.target.closest("[data-enlarge]");
      if (btn) { var p = plotById(btn.getAttribute("data-enlarge")); if (p) openModal(p); return; }

      btn = e.target.closest("[data-save]");
      if (btn) {
        // Saved images are always drawn in the light theme, like the PDF report.
        var sp = plotById(btn.getAttribute("data-save"));
        if (sp && window.Plotly) {
          var fig = themed(currentFigure(sp), "light");
          window.Plotly.toImage(fig, { format: "png", scale: 2, width: 1100,
            height: (sp.base.layout && sp.base.layout.height) || 560 })
            .then(function (url) {
              var a = document.createElement("a");
              a.href = url;
              a.download = fileName(sp) + ".png";
              document.body.appendChild(a);
              a.click();
              a.remove();
            });
        }
        return;
      }

      btn = e.target.closest("[data-style-toggle]");
      if (btn) {
        var panelEl = document.getElementById(btn.getAttribute("aria-controls"));
        var open = btn.getAttribute("aria-expanded") === "true";
        btn.setAttribute("aria-expanded", open ? "false" : "true");
        if (panelEl) panelEl.hidden = open;
        return;
      }

      btn = e.target.closest("[data-reset]");
      if (btn) {
        var rp = plotById(btn.getAttribute("data-reset"));
        if (rp) {
          renderPlot(rp);
          var stylePanel = btn.closest(".style-panel");
          if (stylePanel) {
            $$("[data-style]", stylePanel).forEach(function (input) { input.value = input.defaultValue || input.getAttribute("value"); });
            var sel = $("select[data-style]", stylePanel);
            if (sel) sel.selectedIndex = 0;
          }
        }
        return;
      }

      if (e.target.closest("[data-close-modal]") || e.target.id === "plotModal") closeModal();
    });

    document.addEventListener("input", function (e) {
      var el = e.target.closest("[data-style]");
      if (!el) return;
      var id = el.getAttribute("data-plot");
      var kind = el.getAttribute("data-style");
      if (kind === "color") window.setMarkerColor(id, el.value);
      else if (kind === "size") window.setMarkerSize(id, el.value);
      else if (kind === "symbol") window.setMarkerSymbol(id, el.value);
    });

    document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeModal(); });

    initPdfButton();
  }

  /* PDF report: send the figures as they are now (zoom and marker style),
     always drawn in the light theme. */
  function initPdfButton() {
    var btn = $("#downloadPdfBtn");
    if (!btn || !window.fetch) return;
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      if (btn.getAttribute("aria-busy") === "true") return;
      var states = plots.map(function (p) {
        var f = themed(currentFigure(p), "light");
        return { title: p.heading || p.title, data: f.data, layout: f.layout };
      });
      var label = btn.innerHTML;
      btn.setAttribute("aria-busy", "true");
      btn.innerHTML = '<span class="spinner" aria-hidden="true"></span>Preparing the PDF…';
      var body = new FormData();
      body.append("plot_states", JSON.stringify(states));
      fetch(btn.href, { method: "POST", body: body })
        .then(function (r) {
          if (!r.ok) throw new Error("PDF generation failed (" + r.status + ")");
          return r.blob();
        })
        .then(function (blob) {
          var url = URL.createObjectURL(blob);
          var a = document.createElement("a");
          a.href = url;
          a.download = btn.getAttribute("data-filename") || "PySVOrbit_Report.pdf";
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
        })
        .catch(function (err) {
          if (window.console) console.error(err);
          window.alert("Sorry, the PDF report could not be made. Please try again.");
        })
        .then(function () {
          btn.removeAttribute("aria-busy");
          btn.innerHTML = label;
        });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTheme();
    initBusyForms();
    initFitForm();
    initPointTables();
    initPlots();   // before the tabs, so it hears which tab opens first
    initTabs();
  });
})();
