<script lang="ts">
	import { resolve } from '$app/paths';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { useRuntimeStatus } from '#lib/hooks/runtime-status.svelte.ts';
	import { refresh } from '#lib/remote-calls.ts';
	import { getReaderCameras, saveReaderCameras } from '#lib/remote/identities.remote.ts';

	// A reader reads the name an individual carries on itself, such as the number on its ear tag,
	// from the pictures of the cameras switched on here. The switches are saved together, since
	// every save restarts the detector.
	let { kind, cameras }: { kind: string; cameras: { id: string; name: string }[] } = $props();
	const saved = $derived(await getReaderCameras(kind));
	// What the switches show while it differs from what is saved.
	let chosen = $state<string[]>();
	const saving = new Attempt();
	const reading = $derived(chosen ?? saved ?? []);
	const changed = $derived(
		!!saved && (reading.length !== saved.length || reading.some((id) => !saved.includes(id)))
	);

	// On recordings of a camera that names cows by their tags, a picture shrunk to this width
	// already lost names; the small second stream of a camera is half of it.
	const WIDTH_MIN = 1280;
	const monitor = useRuntimeStatus();
	/** How large a camera's picture is when that is too small to read in. */
	const tooSmall = (id: string) => {
		const picture = monitor.runtime.cameras.find((camera) => camera.id === id)?.picture;
		return picture && parseInt(picture) < WIDTH_MIN ? picture : undefined;
	};

	const save = () =>
		saving.run(async () => {
			await saveReaderCameras({ kind, cameras: reading });
			await refresh(getReaderCameras(kind));
			chosen = undefined;
		}, 'Could not save settings.');
</script>

{#if saved && cameras.length}
	<section class="flex flex-col gap-3" aria-labelledby="name-readers">
		<div class="flex flex-col gap-1">
			<h2 id="name-readers" class="text-base font-semibold">Names read from the picture</h2>
			<p class="text-sm leading-relaxed text-muted-foreground">
				A name an individual carries on itself, such as the number on an ear tag, can be read from a
				camera’s picture and is then its name. Turn this on for the cameras that see the individuals
				from close by: the characters have to stand large enough in the picture to be read.
			</p>
		</div>
		<form
			class="panel flex flex-col gap-4 p-4"
			onsubmit={(event) => {
				event.preventDefault();
				void save();
			}}
		>
			<Field.Group class="gap-4">
				{#each cameras as camera (camera.id)}
					{const small = $derived(reading.includes(camera.id) && tooSmall(camera.id))}
					<Field.Field orientation="horizontal" data-disabled={saving.pending}>
						<Field.Content>
							<Field.Label for={`reader-${camera.id}`}>{camera.name}</Field.Label>
							{#if small}
								<p class="text-sm text-danger-foreground">
									This camera gives a picture of {small}, usually too small to read a name or number
									in.
									<a class="underline" href={resolve(`streams/${encodeURIComponent(camera.id)}`)}>
										Choose its largest stream
									</a>.
								</p>
							{/if}
						</Field.Content>
						<Switch
							id={`reader-${camera.id}`}
							checked={reading.includes(camera.id)}
							onCheckedChange={(on) =>
								(chosen = cameras
									.map(({ id }) => id)
									.filter((id) => (id === camera.id ? on : reading.includes(id))))}
							disabled={saving.pending}
						/>
					</Field.Field>
				{/each}
			</Field.Group>
			<p class="text-sm text-muted-foreground">
				Saving restarts monitoring for a moment so the detector picks up the change.
			</p>
			{#if saving.error}
				<p role="alert" class="text-sm text-danger-foreground">{saving.error}</p>
			{/if}
			<div>
				<Button type="submit" disabled={saving.pending || !changed}>Save</Button>
			</div>
		</form>
	</section>
{/if}
