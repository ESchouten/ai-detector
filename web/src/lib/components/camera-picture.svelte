<script lang="ts" module>
	import { resolve } from '$app/paths';
	import { CameraPictures } from '$lib/camera-pictures';
	const pictures = new CameraPictures(() => resolve('/cameras/pictures'));
</script>

<script lang="ts">
	import { onMount, type Snippet } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import CameraDetections from './camera-detections.svelte';
	import type { DetectionBox, OverlayMode } from '$lib/live-preview';
	let {
		id,
		label,
		monitored = false,
		caption,
		onselect,
		onpill,
		selected,
		overlay,
		ownShape = false,
		overlayMode = 'full'
	}: {
		id: string;
		label: string;
		monitored?: boolean;
		/** Replaces the camera name along the bottom of the picture. */
		caption?: Snippet;
		/** Makes detection boxes with an identity buttons, for naming who they are. */
		onselect?: (box: DetectionBox) => void;
		/** Makes only the name pills buttons, where a tap on the picture itself does something else. */
		onpill?: (box: DetectionBox) => void;
		/** The sighting being named; its outline stands out. */
		selected?: string;
		/** Drawn over the picture, given its size in pixels. */
		overlay?: Snippet<[{ width: number; height: number }]>;
		/** Gives the box the picture's own shape, so a picture to draw or tap on is as large as fits. */
		ownShape?: boolean;
		overlayMode?: OverlayMode;
	} = $props();
	let size = $state<{ width: number; height: number }>();
	let failed = $state(false);
	let picture = $state<string>();
	let version = $state(0);
	let container: HTMLDivElement;
	let visible = $state(false);
	let pageVisible = $state(false);
	const active = $derived(visible && pageVisible);

	onMount(() => {
		const observer = new IntersectionObserver(([entry]) => (visible = entry.isIntersecting));
		observer.observe(container);
		const visibilityChanged = () => (pageVisible = document.visibilityState === 'visible');
		visibilityChanged();
		document.addEventListener('visibilitychange', visibilityChanged);
		return () => {
			observer.disconnect();
			document.removeEventListener('visibilitychange', visibilityChanged);
		};
	});

	$effect(() => {
		// Asking again after a failure is a new subscription.
		void version;
		if (!active) return;
		const release = pictures.subscribe(id, (url) => {
			if (url) picture = url;
			else failed = true;
		});
		return () => {
			release();
			picture = undefined;
		};
	});
</script>

<div
	bind:this={container}
	class="relative aspect-video overflow-hidden rounded-xl bg-media text-media-foreground"
	style:aspect-ratio={ownShape && size ? `${size.width} / ${size.height}` : undefined}
>
	{#if active && picture && !failed}
		<img
			src={picture}
			alt={`${label} live picture`}
			class="size-full object-contain"
			onload={(event) => {
				const image = event.currentTarget as HTMLImageElement;
				size = { width: image.naturalWidth, height: image.naturalHeight };
			}}
		/>
		{#if overlay && size}{@render overlay(size)}{/if}
	{/if}
	{#if active && !failed && monitored}<CameraDetections
			{id}
			{label}
			{onselect}
			{onpill}
			{selected}
			mode={overlayMode}
		/>{/if}
	{#if active && !failed && !picture}
		<p
			role="status"
			class="absolute inset-0 flex items-center justify-center pb-6 text-sm text-media-foreground/70"
		>
			Connecting…
		</p>
	{/if}
	{#if failed}
		<div class="absolute inset-0 flex flex-col items-center justify-center gap-3 px-4 pb-6">
			<p role="status" class="text-center text-sm text-media-foreground/70">
				The live picture is unavailable.
			</p>
			<Button
				type="button"
				variant="secondary"
				size="sm"
				class="relative z-20"
				onclick={() => {
					failed = false;
					version += 1;
				}}>Try again</Button
			>
		</div>
	{/if}
	<div
		class="pointer-events-none absolute inset-x-0 bottom-0 flex items-end bg-linear-to-t from-black/80 via-black/35 to-transparent px-3.5 pt-10 pb-3"
	>
		{#if caption}{@render caption()}{:else}
			<p class="min-w-0 truncate text-sm font-medium">{label}</p>
		{/if}
	</div>
</div>
