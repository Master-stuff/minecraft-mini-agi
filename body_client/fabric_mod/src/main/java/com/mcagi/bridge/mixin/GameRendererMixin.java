package com.mcagi.bridge.mixin;

import com.mcagi.bridge.McAgiBridgeMod;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameRenderer.class)
public class GameRendererMixin {
    @Shadow
    private Minecraft minecraft;

    @Inject(method = "renderLevel", at = @At("TAIL"))
    private void mcagi$captureFrameAfterLevel(DeltaTracker deltaTracker, CallbackInfo ci) {
        McAgiBridgeMod.capturer().captureIfDue(this.minecraft);
    }
}
