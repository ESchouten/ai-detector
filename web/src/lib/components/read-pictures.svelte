<script lang="ts">
	import { resolve } from '$app/paths';
	import type { Sighting, SightingRead } from '#lib/individuals.ts';
	import SightingPicture from './sighting-picture.svelte';
	let { sighting, read }: { sighting: Sighting; read: SightingRead } = $props();
</script>

<!-- The picture a name was read from, with where it was found marked, and beside it that part
	enlarged, so a person can check the name. -->
<div class="flex gap-2">
	<div class="relative size-28 shrink-0 overflow-hidden rounded-lg bg-media">
		<SightingPicture {sighting} {read} />
	</div>
	<div class="size-28 shrink-0 overflow-hidden rounded-lg bg-media">
		<img
			src={resolve(`identities/${sighting.kind}/${sighting.id}/read-${read.reader}-found.jpg`)}
			alt=""
			decoding="async"
			class="size-full object-contain"
		/>
	</div>
</div>
