package com.mcagi.bridge.mixin;

import com.mcagi.bridge.McAgiBridgeMod;
import net.minecraft.client.MouseHandler;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MouseHandler.class)
public class MouseHandlerMixin {
    @Shadow
    private double accumulatedDX;

    @Shadow
    private double accumulatedDY;

    @Inject(method = "turnPlayer", at = @At("HEAD"))
    private void mcagi$injectVirtualMouseDelta(double movementTime, CallbackInfo ci) {
        // Convert degrees into MC accumulated pixel deltas (default sensitivity 0.5 -> 0.15 deg/pixel scale).
        double dxDeg = McAgiBridgeMod.hid().consumeDx();
        double dyDeg = McAgiBridgeMod.hid().consumeDy();
        if (dxDeg != 0.0 || dyDeg != 0.0) {
            this.accumulatedDX += dxDeg / 0.15;
            this.accumulatedDY += dyDeg / 0.15;
        }
    }
}
