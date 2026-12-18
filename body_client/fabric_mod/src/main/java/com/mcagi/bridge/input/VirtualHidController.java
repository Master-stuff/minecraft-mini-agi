package com.mcagi.bridge.input;

import com.google.gson.JsonObject;
import com.mcagi.bridge.mixin.KeyboardHandlerInvoker;
import com.mcagi.bridge.mixin.MouseHandlerInvoker;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.client.input.MouseButtonInfo;
import org.lwjgl.glfw.GLFW;

/**
 * Pure virtual HID injector feeding relative dx/dy and keys into MC 1.21.11 MouseHandler/KeyboardHandler.
 */
public class VirtualHidController {
    private volatile double pendingDx = 0.0;
    private volatile double pendingDy = 0.0;
    private volatile boolean forward;
    private volatile boolean back;
    private volatile boolean left;
    private volatile boolean right;
    private volatile boolean jump;
    private volatile boolean sneak;
    private volatile boolean sprint;
    private volatile boolean attack;
    private volatile boolean use;
    private volatile boolean escapeRequested;
    private volatile int requestedHotbarSlot = -1;

    private boolean prevAttack = false;
    private boolean prevUse = false;

    public void enqueueActionJson(JsonObject obj, long tsNs) {
        if (obj.has("dx")) {
            pendingDx += obj.get("dx").getAsDouble();
        }
        if (obj.has("dy")) {
            pendingDy += obj.get("dy").getAsDouble();
        }
        forward = obj.has("forward") && obj.get("forward").getAsBoolean();
        back = obj.has("back") && obj.get("back").getAsBoolean();
        left = obj.has("left") && obj.get("left").getAsBoolean();
        right = obj.has("right") && obj.get("right").getAsBoolean();
        jump = obj.has("jump") && obj.get("jump").getAsBoolean();
        sneak = obj.has("sneak") && obj.get("sneak").getAsBoolean();
        sprint = obj.has("sprint") && obj.get("sprint").getAsBoolean();
        attack = obj.has("attack") && obj.get("attack").getAsBoolean();
        use = obj.has("use") && obj.get("use").getAsBoolean();
        if (obj.has("escape") && obj.get("escape").getAsBoolean()) {
            escapeRequested = true;
        }
        if (obj.has("hotbar_slot") && !obj.get("hotbar_slot").isJsonNull()) {
            requestedHotbarSlot = obj.get("hotbar_slot").getAsInt();
        }
    }

    public double consumeDx() {
        double val = pendingDx;
        pendingDx = 0.0;
        return val;
    }

    public double consumeDy() {
        double val = pendingDy;
        pendingDy = 0.0;
        return val;
    }

    public void applyTick(Minecraft mc) {
        Options opts = mc.options;
        opts.keyUp.setDown(forward);
        opts.keyDown.setDown(back);
        opts.keyLeft.setDown(left);
        opts.keyRight.setDown(right);
        opts.keyJump.setDown(jump);
        opts.keyShift.setDown(sneak);
        opts.keySprint.setDown(sprint);

        // Edge-triggered ESC injection via 1.21.11 KeyEvent record when exiting GUIs on crisis.
        if (escapeRequested) {
            escapeRequested = false;
            long window = mc.getWindow().handle();
            KeyEvent escPress = new KeyEvent(GLFW.GLFW_KEY_ESCAPE, 0, 0);
            ((KeyboardHandlerInvoker) mc.keyboardHandler).mcagi$keyPress(window, GLFW.GLFW_PRESS, escPress);
            ((KeyboardHandlerInvoker) mc.keyboardHandler).mcagi$keyPress(window, GLFW.GLFW_RELEASE, escPress);
        }

        if (requestedHotbarSlot >= 0 && requestedHotbarSlot < 9 && mc.player != null) {
            mc.player.getInventory().setSelectedSlot(requestedHotbarSlot);
            requestedHotbarSlot = -1;
        }

        // Virtual mouse button clicks using 1.21.11 MouseButtonInfo record.
        long window = mc.getWindow().handle();
        if (attack != prevAttack) {
            opts.keyAttack.setDown(attack);
            if (attack) {
                KeyMapping.click(opts.keyAttack.getDefaultKey());
            }
            ((MouseHandlerInvoker) mc.mouseHandler).mcagi$onButton(
                window,
                new MouseButtonInfo(GLFW.GLFW_MOUSE_BUTTON_LEFT, 0),
                attack ? GLFW.GLFW_PRESS : GLFW.GLFW_RELEASE
            );
            prevAttack = attack;
        }
        if (use != prevUse) {
            opts.keyUse.setDown(use);
            if (use) {
                KeyMapping.click(opts.keyUse.getDefaultKey());
            }
            ((MouseHandlerInvoker) mc.mouseHandler).mcagi$onButton(
                window,
                new MouseButtonInfo(GLFW.GLFW_MOUSE_BUTTON_RIGHT, 0),
                use ? GLFW.GLFW_PRESS : GLFW.GLFW_RELEASE
            );
            prevUse = use;
        }
    }
}
