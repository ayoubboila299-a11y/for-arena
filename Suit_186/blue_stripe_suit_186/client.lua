local modelID = 186
local txd, dff
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(dff) then destroyElement(dff) end
    if isElement(txd) then destroyElement(txd) end
    dff, txd = nil, nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("somyri.txd")
    if not txd then outputDebugString("blue_stripe_suit_186: TXD load failed", 1); return end
    dff = engineLoadDFF("somyri.dff")
    if not dff then outputDebugString("blue_stripe_suit_186: DFF load failed", 1); cleanup(); return end
    if not engineImportTXD(txd, modelID) then outputDebugString("blue_stripe_suit_186: TXD import failed", 1); cleanup(); return end
    imported = true
    if not engineReplaceModel(dff, modelID) then outputDebugString("blue_stripe_suit_186: replacement failed", 1); cleanup(); return end
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
