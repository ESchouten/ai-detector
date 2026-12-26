<script lang="ts">
	import { resolve } from '$app/paths';
	import type { Sighting, SightingRead } from '#lib/individuals.ts';

	let {
		sighting,
		index = 0,
		read,
		loading
	}: {
		sighting: Sighting;
		/** Which of its pictures, from 0. */
		index?: number;
		/** Shows the picture this name was read from instead, with where it was found. */
		read?: SightingRead;
		loading?: 'lazy' | 'eager';
	} = $props();
	let width = $state(0);
	let height = $state(0);
	const picture = $derived(read ? `read-${read.reader}-picture` : `crop-${index + 1}`);
	const points = $derived.by(() => {
		if (!read) return sighting.outlines[index]?.join(' ') ?? '';
		const [x1, y1, x2, y2] = read.box;
		return `${x1},${y1} ${x2},${y1} ${x2},${y2} ${x1},${y2}`;
	});
</script>

<!-- Fills its parent, which positions it. The picture keeps its background, so the outline shows
	which one it is. -->
<img
	src={resolve(`identities/${sighting.kind}/${sighting.id}/${picture}.jpg`)}
	alt=""
	{loading}
	decoding="async"
	class="size-full object-contain"
	bind:naturalWidth={width}
	bind:naturalHeight={height}
/>
{#if points && width && height}
	<svg
		viewBox={`0 0 ${width} ${height}`}
		preserveAspectRatio="xMidYMid meet"
		class="pointer-events-none absolute inset-0 size-full"
		stroke-linejoin={read ? 'miter' : 'round'}
		aria-hidden="true"
	>
		<polygon
			{points}
			fill="none"
			stroke="black"
			stroke-opacity="0.6"
			stroke-width="4"
			vector-effect="non-scaling-stroke"
		></polygon>
		<polygon
			{points}
			fill="none"
			stroke="oklch(0.9 0.17 95)"
			stroke-width="2"
			vector-effect="non-scaling-stroke"
		></polygon>
	</svg>
{/if}
