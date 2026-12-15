<script lang="ts" module>
	/** The tapped point as fractions of the picture, which `object-contain` centres in the box. */
	export function tappedPoint(
		event: MouseEvent,
		size: { width: number; height: number }
	): [number, number] {
		const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
		const scale = Math.min(box.width / size.width, box.height / size.height);
		const fraction = (offset: number, length: number, shown: number) =>
			Math.min(1, Math.max(0, (offset - (length - shown) / 2) / shown));
		return [
			fraction(event.clientX - box.left, box.width, size.width * scale),
			fraction(event.clientY - box.top, box.height, size.height * scale)
		];
	}
</script>

<script lang="ts">
	import type { Area } from '$lib/detector-editor';
	let {
		area,
		size,
		corners = false,
		dashed = false
	}: {
		area: Area;
		/** The picture's size in pixels. */
		size: { width: number; height: number };
		/** Mark each corner, while the area is being drawn. */
		corners?: boolean;
		/** Draw it with a dashed line, as the area that is not being drawn. */
		dashed?: boolean;
	} = $props();
	const points = $derived(area.map(([x, y]) => [x * size.width, y * size.height]));
</script>

<svg
	viewBox={`0 0 ${size.width} ${size.height}`}
	preserveAspectRatio="xMidYMid meet"
	class="pointer-events-none absolute inset-0 size-full"
	aria-hidden="true"
>
	<polygon
		points={points.join(' ')}
		fill="white"
		fill-opacity="0.15"
		stroke="white"
		stroke-width="2"
		stroke-dasharray={dashed ? '6 4' : undefined}
		vector-effect="non-scaling-stroke"
	/>
	{#if corners}
		{#each points as [x, y], index (index)}
			<circle
				cx={x}
				cy={y}
				r={Math.max(size.width, size.height) / 120}
				fill="white"
				stroke="black"
				stroke-width="1"
				vector-effect="non-scaling-stroke"
			/>
		{/each}
	{/if}
</svg>
