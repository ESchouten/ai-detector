<script lang="ts">
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { getReaderCameras, saveReaderCameras } from '#lib/remote/identities.remote.ts';

	// A reader reads the name an individual carries on itself, such as the number on its ear tag,
	// from the pictures of the cameras switched on here. The switches are saved together, since
	// every save restarts the detector.
	let { kind, cameras }: { kind: string; cameras: { id: string; name: string }[] } = $props();
	const saved = $derived(await getReaderCameras(kind));
	// What the switches show while it differs from what is saved.
	let chosen = $state<string[]>();
	let pending = $state(false);
	let error = $state('');
	const reading = $derived(chosen ?? saved ?? []);
	const changed = $derived(
		!!saved && (reading.length !== saved.length || reading.some((id) => !saved.includes(id)))
	);

	async function save() {
		pending = true;
		error = '';
		try {
			await saveReaderCameras({ kind, cameras: reading });
			await refresh(getReaderCameras(kind));
			chosen = undefined;
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}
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
					<Field.Field orientation="horizontal" data-disabled={pending}>
						<Field.Content>
							<Field.Label for={`reader-${camera.id}`}>{camera.name}</Field.Label>
						</Field.Content>
						<Switch
							id={`reader-${camera.id}`}
							checked={reading.includes(camera.id)}
							onCheckedChange={(on) =>
								(chosen = cameras
									.map(({ id }) => id)
									.filter((id) => (id === camera.id ? on : reading.includes(id))))}
							disabled={pending}
						/>
					</Field.Field>
				{/each}
			</Field.Group>
			<p class="text-sm text-muted-foreground">
				Saving restarts monitoring for a moment so the detector picks up the change.
			</p>
			{#if error}
				<p role="alert" class="text-sm text-danger-foreground">{error}</p>
			{/if}
			<div>
				<Button type="submit" disabled={pending || !changed}>Save</Button>
			</div>
		</form>
	</section>
{/if}
