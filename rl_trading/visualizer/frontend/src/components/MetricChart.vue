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
  chart = new Chart(canvas.value, {
    type: 'line',
    data: {
      datasets: props.series.map((item) => ({
        label: item.label,
        data: item.data,
        borderWidth: 2,
        pointRadius: item.data.length > 150 ? 0 : 1.5,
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
          title: { display: true, text: 'Training timestep' },
        },
        y: {
          title: { display: Boolean(props.yTitle), text: props.yTitle },
        },
      },
      plugins: {
        legend: { position: 'bottom' },
      },
    },
  })
}

onMounted(render)
watch(() => [props.series, props.yTitle], render, { deep: true })
onBeforeUnmount(() => chart?.destroy())
</script>
