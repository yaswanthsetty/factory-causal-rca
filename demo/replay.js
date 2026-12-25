"use strict";
const element = id => document.getElementById(id);
const run = element("run");
const signal = element("signal");
const loss = element("loss");

function options(select, values, preferred) {
    select.replaceChildren(...Array.from(new Set(values), v => new Option(v, v)));
    if (values.includes(preferred)) select.value = preferred;
}

function showRanking(id, ranking, truth) {
    const items = ranking.map(name => {
        const item = document.createElement("li");
        const label = document.createElement(truth.includes(name) ? "strong" : "span");
        label.textContent = name + (truth.includes(name) ? " · known cause" : "");
        item.append(label);
        return item;
    });
    element(id).replaceChildren(...items);
}

function line(svg, x1, y1, x2, y2, color) {
    const mark = document.createElementNS("http://www.w3.org/2000/svg", "line");
    Object.entries({x1, y1, x2, y2, stroke: color, "stroke-width": 2}).forEach(
        ([key, value]) => mark.setAttribute(key, value));
    svg.append(mark);
}

function render() {
    const c = cases.find(row => row.run === run.value && row.target === signal.value && row.loss === loss.value);
    showRanking("original", c.clean, c.truth);
    showRanking("changed", c.altered, c.truth);
    element("before").textContent = "AP@3  " + c.cleanScore.toFixed(3);
    element("after").textContent = "AP@3  " + c.score.toFixed(3);
    element("warning").textContent = c.missing.length
        ? "Warning: no update received from " + c.missing.join(", ") + "."
        : "All monitored signals reported at least once.";
    element("inventory").textContent = "Monitoring " + c.expectedCount +
        " signals that reported by diagnosis in every reference recording from the other scenarios.";
    const dropped = c.truth.filter(name => c.clean.slice(0, 3).includes(name) && !c.altered.slice(0, 3).includes(name));
    element("verdict").textContent = dropped.length ? "Dropped out: " + dropped.join(", ") : "No originally top-three cause dropped out.";
    element("truth").textContent = "Scenario labels: " + c.truth.join(", ");
    element("record").textContent = c.batch + " / " + c.job;
    const removed = c.events.filter(([, lost]) => lost).length;
    element("timing").textContent = "0 to " + c.diagnosis + " s (diagnosis) · " + removed + " of " + c.events.length + " recorded updates removed";
    const svg = element("timeline");
    svg.replaceChildren();
    line(svg, 12, 31, 788, 31, "#92a6a2");
    for (const [time, lost] of c.events) {
        const x = 12 + 776 * time / c.diagnosis;
        if (lost) {
            line(svg, x-3, 37, x+3, 45, "#a74524");
            line(svg, x+3, 37, x-3, 45, "#a74524");
        } else {
            line(svg, x, 15, x, 28, "#146559");
        }
    }
}

function selectLoss() {
    options(loss, cases.filter(c => c.run === run.value && c.target === signal.value).map(c => c.loss), loss.value);
    render();
}

function selectRun() {
    options(signal, cases.filter(c => c.run === run.value).map(c => c.target), signal.value || "Hyd_Level_Ok");
    selectLoss();
}

options(run, cases.map(c => c.run), "exp_hydraulics/exp_12/run_1");
run.onchange = selectRun;
signal.onchange = selectLoss;
loss.onchange = render;
selectRun();
