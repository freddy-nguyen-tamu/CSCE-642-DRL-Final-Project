<template>
  <figure class="panel live-chart">
    <figcaption>
      <div class="chart-caption-title-row">
        <strong>{{ title }}</strong>
        <div v-if="trends.length" class="chart-trend-list">
          <span
            v-for="trend in trends"
            :key="`${trend.seriesLabel}-${trend.metricKey || title}`"
            :class="['trend-badge', trendClass(trend.status)]"
            :title="trend.seriesLabel"
          >
            {{ trend.seriesLabel }} · {{ trend.label }}
          </span>
        </div>
      </div>
      <span v-if="subtitle" class="muted">{{ subtitle }}</span>
    </figcaption>
    <div class="chart-canvas-wrap">
      <canvas ref="canvas"></canvas>
    </div>
  </figure>
</template>

<script setup>
import { Chart } from 'chart.js/auto'
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'

const props = defineProps({
  title: { type: String, required: true },
  subtitle: { type: String, default: '' },
  series: { type: Array, default: () => [] },
  trends: { type: Array, default: () => [] },
  yTitle: { type: String, default: '' },
})

const trendClass = (status) => {
  if (status === 'improving') return 'trend-positive'
  if (status === 'worsening') return 'trend-negative'
  return 'trend-neutral'
}

const canvas = ref(null)
let chart = null

const render = () => {
  if (!canvas.value) return
  if (chart) chart.destroy()
  // Match plot annotations and grid lines to the page's ink-and-paper palette.
  const style = getComputedStyle(document.documentElement)
  const token = (name, fallback) => style.getPropertyValue(name).trim() || fallback
  const textColor = token('--ink-soft', '#6b655d')
  const lineColor = token('--paper-line', '#d8d0bd')
  const sheetColor = token('--paper-sheet', '#fffdf5')
  const headingColor = token('--ink', '#41403e')
  const chartFont = 'Neucha, "Comic Sans MS", "Segoe Print", cursive'
  const axisFont = { family: chartFont, size: 12 }
  chart = new Chart(canvas.value, {
    type: 'line',
    data: {
      datasets: props.series.map((item) => ({
        label: item.label,
        data: item.data,
        borderWidth: 2.3,
        borderCapStyle: 'round',
        pointRadius: item.data.length > 150 ? 0 : 1.6,
        pointHoverRadius: 4,
        tension: 0.15,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: 'nearest', intersect: false },
      scales: {
        x: {
          type: 'linear',
          grid: { color: lineColor, lineWidth: 0.65 },
          ticks: { color: textColor, font: axisFont },
          title: { display: true, text: 'Training timestep', color: textColor, font: axisFont },
        },
        y: {
          grid: { color: lineColor, lineWidth: 0.65 },
          ticks: { color: textColor, font: axisFont },
          title: { display: Boolean(props.yTitle), text: props.yTitle, color: textColor, font: axisFont },
        },
      },
      plugins: {
        legend: { position: 'bottom', labels: { color: textColor, font: axisFont, boxWidth: 18, padding: 14 } },
        tooltip: {
          backgroundColor: sheetColor,
          titleColor: headingColor,
          bodyColor: headingColor,
          borderColor: lineColor,
          borderWidth: 1,
          titleFont: axisFont,
          bodyFont: axisFont,
        },
      },
    },
  })
}

onMounted(render)
watch(() => [props.series, props.yTitle], render, { deep: true })
onBeforeUnmount(() => chart?.destroy())
</script>
