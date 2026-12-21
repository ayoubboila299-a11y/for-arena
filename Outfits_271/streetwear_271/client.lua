-- Choose an outfit from 1 to 7 here, then restart this resource.
local outfit = 1
local modelID = 271
local txd
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(txd) then destroyElement(txd) end
    txd = nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    if type(outfit) ~= "number" or outfit % 1 ~= 0 or outfit < 1 or outfit > 7 then
        outputDebugString("streetwear_271: choose an outfit from 1 to 7", 1)
        return
    end
    txd = engineLoadTXD(string.format("variants/%02d.txd", outfit))
    if not txd then outputDebugString("streetwear_271: TXD load failed", 1); return end
    if not engineImportTXD(txd, modelID) then
        outputDebugString("streetwear_271: TXD import failed", 1)
        cleanup()
        return
    end
    imported = true
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
